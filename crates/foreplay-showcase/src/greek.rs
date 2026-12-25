//! A 1950s Greek-island village on the plateau above the southern cliff
//! band, north-west of the harbour: whitewashed cubic houses with blue doors
//! and shutters, stepped lanes paved in grey flags with limewashed joints, a
//! little square with a blue-domed church, a row of windmills on the cliff
//! edge, and a taverna with a grapevine pergola looking out to sea.
//!
//! The street plan (`plan`) is pure 2D and deterministic so `layout.rs`
//! can paint it into the terrain masks (paved lanes, no forest) before the
//! geometry here drapes it on the ground. Houses come from
//! `town::build_district` with the Cyclades variant; the play world gets
//! their footprints through `harbor::building_volumes`.

use crate::layout::Layout;
use crate::mesh::{mat, wall_paint, Content, Mesh, Paint, Rng};
use crate::town::{DistrictLot, HouseVariant};
use crate::townlife::{Anchor, Kind};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Village bounds (xz): on the plateau, south of the island lane, clear of
/// the falls (x < 60) and of the harbour slopes (x > 300).
pub const AREA_LO: Vec2 = Vec2::new(158.0, -90.0);
pub const AREA_HI: Vec2 = Vec2::new(272.0, -4.0);

const WHITE: [f32; 3] = [0.95, 0.945, 0.92];
const BLUE: [f32; 3] = [0.06, 0.24, 0.62];

/// The 2D street plan.
#[derive(Debug, Clone)]
pub struct Plan {
    /// Lanes: polyline (xz) and half width.
    pub lanes: Vec<(Vec<Vec2>, f32)>,
    /// Church square: centre and radius.
    pub square: (Vec2, f32),
    /// Church: centre and facing.
    pub church: (Vec2, Vec2),
    /// Windmills on the cliff edge, and the direction their sails face.
    pub windmills: Vec<(Vec2, Vec2)>,
    /// Taverna lot: centre, facing (toward the cliff path and the sea), w, d.
    pub taverna: (Vec2, Vec2, f32, f32),
}

fn lane_x(x0: f32, x1: f32, z: impl Fn(f32) -> f32) -> Vec<Vec2> {
    let n = ((x1 - x0) / 2.0).ceil() as usize;
    (0..=n).map(|i| {
        let x = x0 + (x1 - x0) * i as f32 / n as f32;
        Vec2::new(x, z(x))
    }).collect()
}

fn lane_z(z0: f32, z1: f32, x: impl Fn(f32) -> f32) -> Vec<Vec2> {
    let n = ((z1 - z0).abs() / 2.0).ceil() as usize;
    (0..=n).map(|i| {
        let z = z0 + (z1 - z0) * i as f32 / n as f32;
        Vec2::new(x(z), z)
    }).collect()
}

pub fn plan() -> Plan {
    let sq = Vec2::new(214.0, -42.0);
    let lanes = vec![
        // the cliff path along the edge
        (lane_x(164.0, 260.0, |x| -18.0 + 1.5 * (x * 0.07).sin()), 1.7),
        // the main lane through the square
        (lane_x(164.0, 264.0, |x| -42.0 + 2.5 * (x * 0.05 + 1.0).sin()), 1.5),
        // the upper lane
        (lane_x(168.0, 258.0, |x| -66.0 + 2.0 * (x * 0.06 + 2.0).sin()), 1.3),
        // stepped cross lanes down the slope
        (lane_z(-78.0, -18.0, |z| 182.0 + 1.8 * (z * 0.1).sin()), 1.2),
        (lane_z(-36.0, -18.0, |z| 214.0 + 0.8 * (z * 0.2).sin()), 1.3),
        (lane_z(-78.0, -44.0, |z| 203.0 + 1.2 * (z * 0.12).sin()), 1.1),
        (lane_z(-78.0, -18.0, |z| 246.0 + 1.6 * (z * 0.09 + 1.0).sin()), 1.2),
    ];
    let windmills = [170.0f32, 185.0, 199.5].iter().map(|x| (Vec2::new(*x, -8.5 + 0.8 * (x * 0.3).sin()), Vec2::new(0.35, 1.0).normalize())).collect();
    Plan { lanes, square: (sq, 8.0), church: (sq - Vec2::Y * 12.4, Vec2::Y), windmills, taverna: (Vec2::new(232.5, -30.2), Vec2::Y, 8.4, 6.0) }
}

fn seg_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Distance from p to the nearest lane edge (negative inside a lane).
pub fn lane_dist(plan: &Plan, p: Vec2) -> f32 {
    let mut d = f32::MAX;
    for (pts, hw) in &plan.lanes {
        for w in pts.windows(2) {
            d = d.min(seg_dist(p, w[0], w[1]) - hw);
        }
    }
    d.min(p.distance(plan.square.0) - plan.square.1)
}

#[derive(Debug, Clone, Copy)]
struct Rect {
    c: Vec2,
    x: Vec2,
    z: Vec2,
    hw: f32,
    hd: f32,
}

impl Rect {
    fn new(c: Vec2, fwd: Vec2, w: f32, d: f32) -> Self {
        let z = fwd.normalize();
        Self { c, x: Vec2::new(z.y, -z.x), z, hw: w * 0.5, hd: d * 0.5 }
    }
    fn corners(&self) -> [Vec2; 4] {
        let (x, z) = (self.x * self.hw, self.z * self.hd);
        [self.c - x - z, self.c + x - z, self.c + x + z, self.c - x + z]
    }
    fn samples(&self) -> Vec<Vec2> {
        let mut v = self.corners().to_vec();
        v.push(self.c);
        for k in 0..4 {
            v.push((v[k] + v[(k + 1) % 4]) * 0.5);
        }
        v
    }
    /// Separating-axis overlap test (with a small tolerance for shared walls).
    fn overlaps(&self, o: &Rect) -> bool {
        for ax in [self.x, self.z, o.x, o.z] {
            let proj = |r: &Rect| r.x.dot(ax).abs() * r.hw + r.z.dot(ax).abs() * r.hd;
            if (self.c - o.c).dot(ax).abs() > proj(self) + proj(o) - 0.1 {
                return false;
            }
        }
        true
    }
}

/// The built village.
#[derive(Debug)]
pub struct Greek {
    pub content: Content,
    pub life: Vec<Anchor>,
    pub foundations: Vec<(Vec<Vec2>, f32)>,
}

/// Lots along both sides of the lanes, facing them, packed into terraces.
fn lots(lay: &Layout, plan: &Plan) -> Vec<DistrictLot> {
    let mut rng = Rng::new(0x6E_EE4);
    let mut out: Vec<DistrictLot> = Vec::new();
    let mut rects: Vec<Rect> = Vec::new();
    // reserved: church (with apse), windmills, taverna and its pergola
    let (cc, cf) = plan.church;
    rects.push(Rect::new(cc - cf * 1.2, cf, 7.4, 12.4));
    for (p, _) in &plan.windmills {
        rects.push(Rect::new(*p, Vec2::Y, 7.5, 7.5));
    }
    let (tc, tf, tw, td) = plan.taverna;
    rects.push(Rect::new(tc + tf * 2.4, tf, tw + 1.0, td + 5.0));
    out.push(DistrictLot { c: tc, fwd: tf, w: tw, d: td, floors: 1, seed: 0x7A4E, var: HouseVariant::Cyclades });
    let ok = |r: &Rect, rects: &[Rect]| -> bool {
        let (mut gmin, mut gmax) = (f32::MAX, f32::MIN);
        for q in r.samples() {
            if q.x < AREA_LO.x || q.y < AREA_LO.y || q.x > AREA_HI.x || q.y > AREA_HI.y {
                return false;
            }
            if lane_dist(plan, q) < 0.25 {
                return false;
            }
            let g = lay.h(q.x, q.y);
            if g < 45.0 {
                return false;
            }
            gmin = gmin.min(g);
            gmax = gmax.max(g);
        }
        let lm = Vec2::new(lay.lookout.x, lay.lookout.z);
        let sp = Vec2::new(lay.spire.x, lay.spire.z);
        gmax - gmin < 3.2 && lm.distance(r.c) > 16.0 && sp.distance(r.c) > 16.0 && !rects.iter().any(|o| o.overlaps(r))
    };
    for (li, (pts, hw)) in plan.lanes.iter().enumerate() {
        for side in [-1.0f32, 1.0] {
            // the cliff path only gets houses on its landward side
            if li == 0 && side > 0.0 {
                continue;
            }
            let mut s = rng.range(0.0, 2.0);
            let total: f32 = pts.windows(2).map(|w| w[0].distance(w[1])).sum();
            while s < total {
                // point and tangent at arc length s
                let mut acc = 0.0;
                let (mut p, mut t) = (pts[0], (pts[1] - pts[0]).normalize());
                for w in pts.windows(2) {
                    let l = w[0].distance(w[1]);
                    if acc + l >= s {
                        t = (w[1] - w[0]).normalize();
                        p = w[0] + t * (s - acc);
                        break;
                    }
                    acc += l;
                }
                let mut n = Vec2::new(-t.y, t.x);
                // E-W lanes: side +1 = south; N-S lanes: side +1 = east
                if (li < 3 && n.y < 0.0) || (li >= 3 && n.x < 0.0) {
                    n = -n;
                }
                let n = n * side;
                let w = rng.range(4.8, 7.4);
                let d = rng.range(4.8, 6.8);
                let c = p + n * (hw + 0.35 + d * 0.5) + t * (w * 0.5);
                let r = Rect::new(c, -n, w, d);
                if ok(&r, &rects) {
                    rects.push(r);
                    let floors = if rng.f() < 0.42 { 2 } else { 1 };
                    out.push(DistrictLot { c, fwd: -n, w, d, floors, seed: rng.next_u64(), var: HouseVariant::Cyclades });
                    s += w + if rng.f() < 0.7 { 0.05 } else { rng.range(1.2, 2.6) };
                } else {
                    s += 1.0;
                }
            }
        }
    }
    out
}

/// Lane paving draped on the ground as short level treads with risers
/// between them (the steeper the lane, the taller the risers), grey flags
/// with limewashed joints, whitewashed risers and edges.
fn stepped_lane(m: &mut Mesh, lay: &Layout, pts: &[Vec2], hw: f32, lift: f32) {
    let flags = Paint::new(mat::FLAG_WASHED, [0.56, 0.54, 0.50]).aux(1.0);
    let lime = Paint::new(mat::PLASTER, WHITE);
    let tread = 0.9;
    let mut prev: Option<(Vec2, Vec2, f32)> = None;
    let mut s_acc = 0.0;
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let l = a.distance(b);
        let t = (b - a) / l.max(1e-5);
        let n = Vec2::new(-t.y, t.x);
        let k = (l / tread).ceil().max(1.0) as usize;
        for j in 0..k {
            let p0 = a + t * (l * j as f32 / k as f32);
            let p1 = a + t * (l * (j + 1) as f32 / k as f32);
            let mut y = f32::MIN;
            for q in [p0 + n * hw, p0 - n * hw, p1 + n * hw, p1 - n * hw] {
                y = y.max(lay.h(q.x, q.y));
            }
            let y = y + lift;
            let v = |p: Vec2, yy: f32| Vec3::new(p.x, yy, p.y);
            let (s0, s1) = (s_acc, s_acc + p0.distance(p1));
            s_acc = s1;
            let mut tq = [v(p0 - n * hw, y), v(p0 + n * hw, y), v(p1 + n * hw, y), v(p1 - n * hw, y)];
            let mut tu = [Vec2::new(s0, -hw), Vec2::new(s0, hw), Vec2::new(s1, hw), Vec2::new(s1, -hw)];
            if (tq[1] - tq[0]).cross(tq[2] - tq[0]).y < 0.0 {
                tq.reverse();
                tu.reverse();
            }
            m.quad(tq, tu, &flags);
            // riser to the previous tread
            if let Some((q0, qn, py)) = prev {
                let (lo, hi) = (py.min(y), py.max(y));
                if hi - lo > 0.02 {
                    let face = if y > py { -1.0 } else { 1.0 };
                    let ff = Vec3::new(t.x, 0.0, t.y) * face;
                    let mut quad = [v(q0 - qn * hw, lo), v(q0 + qn * hw, lo), v(q0 + qn * hw, hi), v(q0 - qn * hw, hi)];
                    let nn = (quad[1] - quad[0]).cross(quad[2] - quad[0]);
                    if nn.dot(ff) < 0.0 {
                        quad.reverse();
                    }
                    m.quad(quad, [Vec2::new(0.0, lo), Vec2::new(2.0 * hw, lo), Vec2::new(2.0 * hw, hi), Vec2::new(0.0, hi)], &lime);
                }
            }
            // whitewashed kerbs down to the ground on both sides
            for sd in [-1.0f32, 1.0] {
                let (e0, e1) = (p0 + n * hw * sd, p1 + n * hw * sd);
                let g = lay.h(e0.x, e0.y).min(lay.h(e1.x, e1.y)) - 0.15;
                let mut quad = [v(e0, g), v(e1, g), v(e1, y + 0.005), v(e0, y + 0.005)];
                let nn = (quad[1] - quad[0]).cross(quad[2] - quad[0]);
                if nn.dot(Vec3::new(n.x * sd, 0.0, n.y * sd)) < 0.0 {
                    quad.reverse();
                }
                m.quad(quad, [Vec2::new(s0, g), Vec2::new(s1, g), Vec2::new(s1, y), Vec2::new(s0, y)], &lime);
            }
            prev = Some((p1, n, y));
        }
    }
}

/// Surface of revolution from stacked cylinder bands; profile = (radius, y).
fn lathe(m: &mut Mesh, base: Vec3, prof: &[(f32, f32)], segs: u32, paint: &Paint) {
    for w in prof.windows(2) {
        let ((r0, y0), (r1, y1)) = (w[0], w[1]);
        if y1 - y0 < 1e-4 {
            continue;
        }
        m.cylinder(Mat4::from_translation(base + Vec3::Y * y0), r0, r1, y1 - y0, segs, false, paint);
    }
}

/// Round whitewashed stone windmill with a conical timber cap and eight
/// spars carrying triangular canvas sails, guyed to a bowsprit.
fn windmill(m: &mut Mesh, lay: &Layout, c: Vec2, face: Vec2, seed: u64) -> (Vec<Vec2>, f32) {
    let mut rng = Rng::new(seed);
    let mut g = f32::MAX;
    let mut gmax = f32::MIN;
    for k in 0..8 {
        let a = k as f32 * TAU / 8.0;
        let q = c + Vec2::new(a.cos(), a.sin()) * 2.7;
        g = g.min(lay.h(q.x, q.y));
        gmax = gmax.max(lay.h(q.x, q.y));
    }
    let base = Vec3::new(c.x, g - 0.5, c.y);
    let top = gmax + 7.2;
    let h = top - base.y;
    let wall = wall_paint(Paint::new(mat::PLASTER, WHITE), gmax, top);
    // tower, slightly tapering, with a plinth
    m.cylinder(Mat4::from_translation(base), 2.75, 2.75, 0.9, 20, false, &wall);
    m.cylinder(Mat4::from_translation(base + Vec3::Y * 0.9), 2.6, 2.25, h - 0.9, 20, false, &wall);
    // door and two little windows, toward the path
    let f3 = Vec3::new(face.x, 0.0, face.y).normalize();
    let side = Vec3::Y.cross(f3).normalize();
    let door = Paint::new(mat::WOOD_PAINT, BLUE);
    let back = -f3;
    let r_at = |y: f32| 2.6 - 0.35 * ((y - base.y - 0.9) / (h - 0.9)).clamp(0.0, 1.0);
    let dpos = Vec3::new(c.x, gmax, c.y) + back * (r_at(gmax + 1.0) - 0.02);
    m.cuboid(Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Z, back), dpos + Vec3::Y * 1.0), Vec3::new(0.5, 1.0, 0.06), &door);
    for (dy, dx) in [(3.6f32, 0.6f32), (5.6, -0.4)] {
        let p = Vec3::new(c.x, gmax + dy, c.y) + side * dx;
        let rr = r_at(p.y);
        let dir = (back * (rr * rr - dx * dx).max(0.0).sqrt() + side * dx).normalize();
        m.cuboid(Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Z, dir), Vec3::new(c.x, p.y, c.y) + dir * (rr - 0.04)), Vec3::new(0.28, 0.38, 0.06), &Paint::new(mat::GLASS_DARK, [0.05, 0.06, 0.07]));
    }
    // conical timber cap
    let wood = Paint::new(mat::WOOD_PLANK, [0.34, 0.25, 0.17]);
    let cap_base = Vec3::new(c.x, top, c.y);
    m.cylinder(Mat4::from_translation(cap_base - Vec3::Y * 0.15), 2.45, 2.45, 0.2, 20, false, &wood);
    m.cylinder(Mat4::from_translation(cap_base), 2.45, 0.08, 2.3, 20, false, &wood);
    // axle out through the cap toward the wind (the sea)
    let hub = cap_base + Vec3::Y * 0.85 + f3 * 2.6;
    let axle = Quat::from_rotation_arc(Vec3::Y, f3);
    m.cylinder(Mat4::from_rotation_translation(axle, cap_base + Vec3::Y * 0.85 - f3 * 0.5), 0.16, 0.13, 3.2, 8, true, &wood);
    // bowsprit and spars
    let tip = hub + f3 * 2.2;
    m.cylinder(Mat4::from_rotation_translation(axle, hub), 0.06, 0.04, 2.2, 6, true, &wood);
    let canvas = Paint::new(mat::FABRIC, [0.86, 0.82, 0.72]);
    let rope = Paint::new(mat::FABRIC, [0.52, 0.44, 0.32]);
    let spin = rng.f() * TAU;
    let up = Vec3::Y;
    let rside = f3.cross(up).normalize();
    let len = 6.6;
    for k in 0..8 {
        let a = spin + k as f32 * TAU / 8.0;
        let d = up * a.cos() + rside * a.sin();
        let end = hub + d * len;
        let q = Quat::from_rotation_arc(Vec3::Y, d);
        m.cylinder(Mat4::from_rotation_translation(q, hub), 0.06, 0.035, len, 5, false, &wood);
        // guy from the spar tip to the bowsprit
        let gl = tip.distance(end);
        m.cylinder(Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Y, (tip - end) / gl), end), 0.012, 0.012, gl, 3, false, &rope);
        // triangular sail, wrapped on some spars
        if k % 2 == 0 || rng.f() < 0.3 {
            let next = up * (a + 0.55).cos() + rside * (a + 0.55).sin();
            let s0 = hub + d * 1.2;
            let s1 = end - d * 0.2;
            let s2 = hub + next * (len * 0.82) - f3 * 0.25;
            let nn = (s1 - s0).cross(s2 - s0).normalize_or_zero();
            let (va, vb, vc) = (m.vertex(s0, nn, Vec2::new(0.0, 0.0), &canvas), m.vertex(s1, nn, Vec2::new(5.2, 0.0), &canvas), m.vertex(s2, nn, Vec2::new(3.0, 2.4), &canvas));
            m.tri(va, vb, vc);
        } else {
            // furled: canvas wrapped round the spar
            m.cylinder(Mat4::from_rotation_translation(q, hub + d * 1.2), 0.13, 0.08, len - 1.6, 6, false, &canvas);
        }
    }
    let pts = (0..8).map(|k| {
        let a = k as f32 * TAU / 8.0;
        c + Vec2::new(a.cos(), a.sin()) * 2.75
    }).collect();
    (pts, base.y - 0.1)
}

/// Taverna terrace: a vine pergola on whitewashed pillars in front of the
/// taverna, tables and chairs beneath, amphorae and pots by the wall.
fn taverna(m: &mut Mesh, lay: &Layout, plan: &Plan, life: &mut Vec<Anchor>) {
    let (c, f, w, d) = plan.taverna;
    let side = Vec2::new(f.y, -f.x);
    let front = c + f * (d * 0.5);
    let depth = 4.6;
    let mut y = f32::MIN;
    for (sx, sz) in [(-1.0, 0.0), (1.0, 0.0), (-1.0, 1.0), (1.0, 1.0)] {
        let q = front + side * (w * 0.5 * sx) + f * (depth * sz);
        y = y.max(lay.h(q.x, q.y));
    }
    // terrace floor
    let flags = Paint::new(mat::FLAG_WASHED, [0.60, 0.57, 0.52]).aux(1.0);
    let v = |p: Vec2, yy: f32| Vec3::new(p.x, yy, p.y);
    let fy = y + 0.12;
    let (a, b2, c2, d2) = (front - side * (w * 0.5), front + side * (w * 0.5), front + side * (w * 0.5) + f * depth, front - side * (w * 0.5) + f * depth);
    m.quad([v(a, fy), v(d2, fy), v(c2, fy), v(b2, fy)], [Vec2::new(0.0, 0.0), Vec2::new(0.0, depth), Vec2::new(w, depth), Vec2::new(w, 0.0)], &flags);
    let lime = wall_paint(Paint::new(mat::PLASTER, WHITE), y - 0.3, fy);
    for (p, q) in [(a, d2), (d2, c2), (c2, b2)] {
        let g = lay.h(p.x, p.y).min(lay.h(q.x, q.y)) - 0.3;
        let mut quad = [v(p, g), v(q, g), v(q, fy), v(p, fy)];
        let out = ((p + q) * 0.5 - (front + f * depth * 0.5)).normalize();
        let nn = (quad[1] - quad[0]).cross(quad[2] - quad[0]);
        if nn.dot(Vec3::new(out.x, 0.0, out.y)) < 0.0 {
            quad.reverse();
        }
        m.quad(quad, [Vec2::new(0.0, g), Vec2::new(p.distance(q), g), Vec2::new(p.distance(q), fy), Vec2::new(0.0, fy)], &lime);
    }
    // pillars and timber rafters
    let pillar = wall_paint(Paint::new(mat::PLASTER, WHITE), fy, fy + 2.6);
    let wood = Paint::new(mat::WOOD_PLANK, [0.36, 0.27, 0.19]);
    let ph = 2.55;
    let rot = Quat::from_rotation_y(f.x.atan2(f.y));
    for k in 0..4 {
        let t = -0.5 + k as f32 / 3.0;
        let p = front + side * (w * 0.92 * t) + f * (depth - 0.2);
        m.cuboid(Mat4::from_rotation_translation(rot, v(p, fy + ph * 0.5)), Vec3::new(0.16, ph * 0.5, 0.16), &pillar);
    }
    let beam_y = fy + ph + 0.08;
    let p0 = front + f * (depth - 0.2);
    m.cuboid(Mat4::from_rotation_translation(rot, v(p0, beam_y)), Vec3::new(w * 0.5, 0.08, 0.09), &wood);
    m.cuboid(Mat4::from_rotation_translation(rot, v(front + f * 0.1, beam_y)), Vec3::new(w * 0.5, 0.06, 0.07), &wood);
    let n_r = 7;
    for k in 0..n_r {
        let t = -0.5 + k as f32 / (n_r - 1) as f32;
        let p = front + side * (w * 0.96 * t) + f * (depth * 0.5);
        m.cuboid(Mat4::from_rotation_translation(rot, v(p, beam_y + 0.12)), Vec3::new(0.05, 0.05, depth * 0.55), &wood);
    }
    // grapevine over the rafters, a trunk twisting up one pillar
    let (nx, nz) = ((w / 1.15).round().max(1.0) as usize, (depth / 1.15).round().max(1.0) as usize);
    for i in 0..nx {
        for j in 0..nz {
            if (i * 7 + j * 3) % 9 == 4 {
                continue; // a few gaps let the light through
            }
            let p = front + side * (w * ((i as f32 + 0.5) / nx as f32 - 0.5)) + f * (depth * (j as f32 + 0.5) / nz as f32);
            life.push(Anchor::new(Kind::VineTop, v(p, beam_y + 0.17), Vec3::new(f.x, 0.0, f.y), Vec3::new(w / nx as f32 * 1.1, 1.0, depth / nz as f32 * 1.1), 0x7E4E + (i * 31 + j) as u64));
        }
    }
    let trunk_base = front + side * (w * 0.46) + f * (depth - 0.45);
    let bark = Paint::new(mat::BARK, [0.30, 0.24, 0.18]);
    let mut last = v(trunk_base, fy);
    for k in 1..=8 {
        let t = k as f32 / 8.0;
        let q = v(trunk_base, fy + t * (ph + 0.2)) + Vec3::new((t * 9.0).sin() * 0.08, 0.0, (t * 9.0).cos() * 0.08);
        let dl = q - last;
        m.cylinder(Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Y, dl.normalize()), last), 0.06 - 0.03 * t, 0.055 - 0.03 * t, dl.length(), 5, false, &bark);
        last = q;
    }
    // tables (no umbrellas under the vine), amphorae and pots
    let mut rng = Rng::new(0x7AB);
    for k in 0..4 {
        let t = -0.36 + k as f32 * 0.24;
        let p = front + side * (w * t) + f * (depth * if k % 2 == 0 { 0.4 } else { 0.66 });
        crate::town::cafe_table_at(m, v(p, fy), rng.next_u64(), false);
    }
    let clay = Paint::new(mat::TERRACOTTA, [0.62, 0.34, 0.20]);
    for k in 0..3 {
        let p = front - side * (w * 0.5 - 0.5 - k as f32 * 0.7) + f * 0.45;
        lathe(m, v(p, fy), &[(0.06, 0.0), (0.16, 0.12), (0.24, 0.35), (0.25, 0.5), (0.18, 0.72), (0.08, 0.85), (0.07, 0.95), (0.1, 1.0)], 10, &clay);
    }
    life.push(Anchor::new(Kind::BigPot, v(front + side * (w * 0.5 + 0.6) + f * 0.4, fy), Vec3::new(f.x, 0.0, f.y), Vec3::ONE, 0x7E4F));
}

/// Low whitewashed parapet along the sea side of the cliff path, broken where
/// the windmills' paths leave it.
fn parapet(m: &mut Mesh, lay: &Layout, plan: &Plan) {
    let (pts, hw) = &plan.lanes[0];
    let lime = Paint::new(mat::PLASTER, WHITE);
    let cap = Paint::new(mat::PLASTER, [0.90, 0.89, 0.86]);
    for w in pts.windows(2) {
        let t = (w[1] - w[0]).normalize();
        let mut n = Vec2::new(-t.y, t.x);
        if n.y < 0.0 {
            n = -n;
        }
        let (a, b) = (w[0] + n * (hw + 0.25), w[1] + n * (hw + 0.25));
        let mid = (a + b) * 0.5;
        if plan.windmills.iter().any(|(p, _)| (mid.x - p.x).abs() < 2.2) {
            continue;
        }
        if lay.h(mid.x, mid.y) < 45.0 {
            continue;
        }
        let g = lay.h(a.x, a.y).min(lay.h(b.x, b.y));
        let top = lay.h(a.x, a.y).max(lay.h(b.x, b.y)) + 0.7;
        let c = (a + b) * 0.5;
        let l = a.distance(b);
        let rot = Quat::from_rotation_y(t.x.atan2(t.y));
        let hgt = top - (g - 0.3);
        m.cuboid(Mat4::from_rotation_translation(rot, Vec3::new(c.x, g - 0.3 + hgt * 0.5, c.y)), Vec3::new(0.17, hgt * 0.5, l * 0.5 + 0.02), &wall_paint(lime, g, top));
        m.cuboid(Mat4::from_rotation_translation(rot, Vec3::new(c.x, top + 0.04, c.y)), Vec3::new(0.21, 0.04, l * 0.5 + 0.03), &cap);
    }
}

/// Build the village.
pub fn build(lay: &Layout) -> Greek {
    let plan = plan();
    let lots = lots(lay, &plan);
    let mut dist = crate::town::build_district(lay, &lots, &plan.lanes);
    let m = &mut dist.content.opaque;
    let mut foundations = std::mem::take(&mut dist.foundations);
    let mut life = std::mem::take(&mut dist.life);
    for (k, (pts, hw)) in plan.lanes.iter().enumerate() {
        stepped_lane(m, lay, pts, *hw, 0.05 + 0.012 * k as f32);
    }
    // the square: draped flagstones in 1 m cells, a little higher than the lanes
    let (sq, sr) = plan.square;
    let flags = Paint::new(mat::FLAG_WASHED, [0.58, 0.56, 0.52]).aux(1.0);
    let mut x = (sq.x - sr).floor();
    while x < sq.x + sr {
        let mut z = (sq.y - sr).floor();
        while z < sq.y + sr {
            if Vec2::new(x + 0.5, z + 0.5).distance(sq) < sr + 0.3 {
                let cs = [Vec2::new(x, z), Vec2::new(x, z + 1.0), Vec2::new(x + 1.0, z + 1.0), Vec2::new(x + 1.0, z)];
                let ps = cs.map(|q| Vec3::new(q.x, lay.h(q.x, q.y) + 0.14, q.y));
                m.quad(ps, cs, &flags);
            }
            z += 1.0;
        }
        x += 1.0;
    }
    let (cc, cf) = plan.church;
    foundations.push(crate::town::chapel(m, lay, cc, cf, "white.chapel"));
    for (k, (p, face)) in plan.windmills.iter().enumerate() {
        foundations.push(windmill(m, lay, *p, *face, 0x3111 + k as u64));
    }
    taverna(m, lay, &plan, &mut life);
    parapet(m, lay, &plan);
    let _ = PI;
    Greek { content: dist.content, life, foundations }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn village_on_the_plateau() {
        let lay = Layout::new();
        let plan = plan();
        let lots = lots(&lay, &plan);
        println!("greek lots {}", lots.len());
        assert!(lots.len() >= 30, "lots {}", lots.len());
        // lots stay off the lanes and on the plateau
        for l in &lots {
            let r = Rect::new(l.c, l.fwd, l.w, l.d);
            for q in r.samples() {
                assert!(lane_dist(&plan, q) > 0.2, "lot on a lane at {q:?}");
                assert!(lay.h(q.x, q.y) > 44.0);
            }
        }
        // no two lots overlap
        for (i, a) in lots.iter().enumerate() {
            for b in &lots[i + 1..] {
                assert!(!Rect::new(a.c, a.fwd, a.w, a.d).overlaps(&Rect::new(b.c, b.fwd, b.w, b.d)), "overlap {:?} {:?}", a.c, b.c);
            }
        }
        let g = build(&lay);
        let tris = g.content.opaque.triangle_count();
        println!("greek opaque {tris} tris, {} sets, {} foundations", g.content.instanced.len(), g.foundations.len());
        // 55 full riviera houses at about 8k triangles; the cluster DAG thins them with distance
        assert!(tris < 600_000, "greek opaque {tris}");
        assert_eq!(g.foundations.len(), lots.len() + 1 + plan.windmills.len());
        for (pts, bottom) in &g.foundations {
            for q in pts {
                assert!(*bottom <= lay.h(q.x, q.y) + 0.05);
            }
        }
    }
}

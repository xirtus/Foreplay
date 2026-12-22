//! The rest of the beach: dune grass, rocks the waves run round, a driftwood log, a surfboard, shells and
//! gulls.
use super::{solids::*, stage::*};
use crate::render::{Inst, Mat, Node, NodeId, Paint, scene::Swarm, textures::Seq};
use crate::{util::smin, v3, volume::Mesh};
use bevy_math::{EulerRot, Mat4, Quat, Vec2, Vec3};
use std::f32::consts::PI;

/// An upright round thing that stops people and balls.
#[derive(Clone, Copy, Debug)]
struct Post {
    x: f32,
    z: f32,
    r: f32,
    y0: f32,
    y1: f32,
}
#[derive(Debug, Default)]
pub struct Env {
    posts: Vec<Post>,
    laid: [usize; 2],
}
impl Env {
    pub fn new(st: &mut Stage) -> Env {
        let mut e = Env::default();
        grass(st);
        e.rocks(st);
        e.wood(st);
        e.board(st);
        shells(st);
        e.lay(st, usize::MAX);
        gulls(st);
        e
    }
    fn post(&mut self, x: f32, z: f32, r: f32, y0: f32, y1: f32) {
        self.posts.push(Post { x, z, r, y0, y1 });
    }
    fn rocks(&mut self, st: &mut Stage) {
        for (x, z, r, k, sy) in [
            (-10.6, -3.1, 0.95, 1.0, 0.85),
            (-11.7, -1.7, 0.75, 2.0, 0.9),
            (-9.5, -4.3, 0.50, 3.0, 0.8),
            (-11.9, -4.6, 1.15, 4.0, 0.95),
            (-8.9, -2.9, 0.30, 5.0, 0.8),
            (-12.1, 0.3, 0.45, 6.0, 0.7),
            (-10.1, -1.6, 0.26, 7.0, 0.8f32),
        ] {
            let ground = st.s.surf(x, z);
            let y = ground + r * 0.22;
            st.s.lump_mesh(22, k * 3.1 + 2.0, 0.70, 0.55, 1.0, sy, 0.9);
            let m = st.s.grid_mesh.clone();
            let col = [0.105, 0.092, 0.080];
            let id = st.c.thing(m, Paint::Stuff, Mat::stuff(9.0, col, col));
            let turn = Quat::from_rotation_y(k * 1.7);
            st.c.node(id).at(v(x, y, z), turn, Vec3::splat(r));
            self.post(x, z, r * 0.86, y - r, y + r * 0.75);
            st.s.sea_rock(x, z, r * 0.88, ground + r * 0.75);
        }
    }
    /// A bleached trunk with two broken limbs, half sunk in the dry sand.
    fn wood(&mut self, st: &mut Stage) {
        let c = st.down(v(5.4, 0.0, 7.6));
        let mut m = Mesh::default();
        let mut limb = |a: Vec3, b: Vec3, r0: f32, r1: f32, rows| {
            let (d, len) = ((b - a).normalize(), (b - a).length());
            let mut g = cylinder(r1, r0, len, 18, rows);
            for i in 0..g.v.len() / 8 {
                let p = at(&g, i);
                let (y, an) = (p.y / len, p.z.atan2(p.x));
                let w = 1.0 + 0.10 * (an * 3.0 + y * 5.0).sin() + 0.05 * (an * 7.0 - y * 9.0).sin();
                let bent = 0.10 * ((y + 0.5) * 3.14).sin() * r0 * 2.0;
                put(&mut g, i, v(p.x * w + bent, p.y, p.z * w));
            }
            normals(&mut g);
            let q = Quat::from_rotation_arc(Vec3::Y, d);
            let t = Mat4::from_rotation_translation(q, c + (a + b) * 0.5);
            weld(&mut m, &g, t, 8.0);
        };
        limb(v(-1.5, 0.10, 0.35), v(1.45, 0.16, -0.30), 0.17, 0.12, 14);
        limb(v(0.5, 0.16, -0.1), v(0.95, 0.72, 0.28), 0.065, 0.03, 8);
        limb(v(-0.35, 0.15, 0.1), v(-0.75, 0.55, -0.45), 0.055, 0.022, 8);
        let mat = Mat::stuff(-1.0, [0.30, 0.265, 0.225], [0.44, 0.40, 0.345]);
        st.c.thing(m, Paint::Stuff, mat);
        for t in [-1.1, -0.45, 0.2, 0.85] {
            self.post(c.x + t, c.z - t * 0.22, 0.16, c.y - 1.0, c.y + 0.32);
        }
    }
    /// A longboard standing in the sand.
    fn board(&mut self, st: &mut Stage) {
        let m = mesh_sdf(
            &mut st.s,
            v3(-0.30, -0.03, -0.16),
            v3(0.30, 2.18, 0.18),
            0.0105,
            |p| {
                let t = sat(p.y / 2.15);
                let w = 0.275
                    * (PI * (0.08 + t * 0.90).min(1.0)).sin().max(0.0).powf(0.55)
                    * (1.0 - 0.12 * t);
                let rocker = 0.10 * ((t - 0.55).max(0.0) / 0.45).powf(2.2);
                let q = Vec2::new(p.x.abs() - w + 0.022, (p.z + rocker).abs() - 0.010);
                let deck = q.max(Vec2::ZERO).length() + q.max_element().min(0.0) - 0.020;
                let fin = (p.x.abs() - 0.005)
                    .max(Vec2::new(p.y - 0.20, p.z - 0.02).length() - 0.13)
                    .max(0.015 - p.z)
                    .max(0.10 - p.y);
                smin(deck.max(-0.01 - p.y).max(p.y - 2.15), fin, 0.006)
            },
        );
        let (x, z) = (7.1, 5.2);
        let mat = Mat::stuff(15.0, [0.02, 0.24, 0.30], [0.82, 0.22, 0.06]);
        let id = st.c.thing(m, Paint::Stuff, mat);
        let y = st.s.surf(x, z) - 0.30;
        st.c.node(id)
            .at(v(x, y, z), ypr(2.75, -0.10, 0.07), Vec3::ONE);
        self.post(x, z, 0.20, -1.0, 2.4);
    }
    /// Shells and weed settle with the sand under them, a few at a time.
    pub fn lay(&mut self, st: &mut Stage, n: usize) {
        for (q, last) in self.laid.iter_mut().enumerate() {
            let many = st.c.swarms[q].at.len();
            for _ in 0..n.min(many) {
                *last = (*last + 1) % many;
                let i = st.c.swarms[q].at[*last];
                let y = st.s.surf(i.pr[0], i.pr[2]) + i.pr[3] * 0.12;
                st.c.swarms[q].at[*last].pr[1] = if n > 999 { y } else { i.pr[1].min(y) };
            }
        }
    }
    /// Where a ball of radius `r` going from `a` to `b` meets something hard: how far along, where, facing.
    pub fn hit(&self, a: Vec3, b: Vec3, r: f32) -> Option<(f32, Vec3, Vec3)> {
        let d = b - a;
        self.posts
            .iter()
            .filter_map(|s| {
                let (o, e) = (Vec2::new(a.x - s.x, a.z - s.z), Vec2::new(d.x, d.z));
                let (aa, bb) = (e.length_squared(), o.dot(e));
                let q = bb * bb - aa * (o.length_squared() - (s.r + r).powi(2));
                if aa < 1e-9 || q <= 0.0 {
                    return None;
                }
                let t = (-bb - q.sqrt()) / aa;
                let p = a + d * t;
                ((0.0..=1.0).contains(&t) && p.y > s.y0 && p.y < s.y1)
                    .then(|| (t, p, v(p.x - s.x, 0.0, p.z - s.z).normalize_or(Vec3::Y)))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }
    /// Keep someone `r` wide out of the hard things and on the stretch of beach that is alive.
    pub fn push(&self, p: &mut Vec3, r: f32) {
        for s in &self.posts {
            let d = Vec2::new(p.x - s.x, p.z - s.z);
            let (l, reach) = (d.length(), s.r + r);
            if l < reach && l > 1e-6 {
                (p.x, p.z) = (s.x + d.x / l * reach, s.z + d.y / l * reach);
            }
        }
        (p.x, p.z) = (p.x.clamp(-12.2, 12.2), p.z.clamp(-10.5, 12.0));
    }
}
/// Marram on the dunes: arched blades in tufts.
fn grass(st: &mut Stage) {
    const N: usize = 9000;
    const ROWS: u32 = 5;
    let mut m = Mesh::default();
    for i in 0..=ROWS {
        for x in [-1.0, 1.0] {
            let p = v(x, i as f32 / ROWS as f32, 0.0);
            vertex(&mut m, p, Vec3::Z, [0.0; 2]);
        }
    }
    for i in 0..ROWS {
        let a = i * 2;
        m.i.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
    }
    st.c.blade = Some(st.c.mesh(m));
    let mut r = Seq::new(91);
    let mut r = || r.f() as f32;
    let a = &mut st.c.grass;
    while a.len() < N {
        let (x, z) = ((r() - 0.5) * 90.0, 10.6 + r().powf(1.5) * 22.0);
        let d = 0.5 + 0.5 * (x * 0.33 + 1.3 * (z * 0.4).sin()).sin() * (z * 0.55 + x * 0.12).sin();
        if r() > d * d * if z < 13.0 { 0.55 } else { 1.0 } {
            continue;
        }
        let (n, h, tone) = (10.0 + r() * 16.0, 0.34 + 0.32 * r(), r());
        let mut i = 0.0;
        while i < n && a.len() < N {
            i += 1.0;
            let (w, d) = (r() * 6.283, r().sqrt() * 0.15);
            a.push([
                [x + w.cos() * d, 0.0, z + w.sin() * d, w + r() - 0.5],
                [
                    h * (0.6 + 0.6 * r()),
                    0.25 + 0.55 * r(),
                    sat(tone * 0.7 + r() * 0.4),
                    0.0,
                ],
            ]);
        }
    }
}
/// Thin fans along the last high-water mark, and dark scraps of weed.
fn shells(st: &mut Stage) {
    let mut fan = cap(22, 9, 1.5);
    for i in 0..fan.v.len() / 8 {
        let p = at(&fan, i);
        let (a, q) = (p.x.atan2(p.z), Vec2::new(p.x, p.z).length());
        let rib = 1.0 + 0.06 * (a * 15.0).cos() * q;
        let narrow = 1.0 - 0.32 * (a.abs() / PI).powf(2.5);
        let y = p.y * 0.42 * (1.0 + 0.10 * (a * 15.0).cos() * q);
        put(&mut fan, i, v(p.x * rib * narrow, y, p.z * rib * narrow));
    }
    normals(&mut fan);
    st.s.lump_mesh(10, 5.0, 0.1, 0.9, 1.0, 0.20, 0.28);
    let weed = st.s.grid_mesh.clone();
    let mut r = Seq::new(17);
    let mut r = || r.f() as f32;
    for (q, m, n, col) in [
        (0, fan, 150, [0.80, 0.70, 0.60]),
        (1, weed, 170, [0.050, 0.042, 0.018]),
    ] {
        let line = |r: &mut dyn FnMut() -> f32| match q {
            1 => 3.55,
            _ if r() < 0.6 => 3.4,
            _ => 4.6,
        };
        let at = (0..n)
            .map(|_| {
                let x = (r() - 0.5) * 25.0;
                let z = line(&mut r)
                    + 0.28 * (x * 0.9).sin()
                    + (r() - 0.5) * if r() < 0.3 { 2.2 } else { 0.45 };
                let tip = (r() - 0.5) * 0.5 + if q == 0 && r() < 0.3 { 3.1 } else { 0.0 };
                let t = Quat::from_euler(EulerRot::XYZ, tip, r() * 6.283, (r() - 0.5) * 0.5);
                let size = if q == 1 {
                    0.008 + 0.024 * r() * r()
                } else {
                    0.009 + 0.013 * r()
                };
                Inst {
                    pr: [x, 0.0, z, size],
                    q: t.to_array(),
                    s: [1.0, 1.0, 1.0, r() * 0.9],
                }
            })
            .collect();
        let mesh = st.c.mesh(m);
        let mat = Mat::stuff(13.0, col, col);
        st.c.swarms.push(Swarm { mesh, mat, at });
    }
}
/// Seven birds riding the wind, two flapping wings each.
fn gulls(st: &mut Stage) {
    let mut m = Mesh::default();
    let mut quad = |p: [[f32; 4]; 4]| {
        let [a, b, c, d] = p.map(|p| vertex(&mut m, v(p[0], p[1], p[2]), Vec3::Y, [p[3], 1.0]));
        m.i.extend([a, b, c, a, c, d]);
    };
    quad([
        [0.0, 0.03, 0.22, 0.0],
        [0.055, 0.0, 0.02, 0.0],
        [0.0, 0.0, -0.26, 0.0],
        [-0.055, 0.0, 0.02, 0.0],
    ]);
    for s in [1.0, -1.0] {
        let a = [s * 0.03, 0.01, 0.09, 0.0];
        let b = [s * 0.03, 0.01, -0.05, 0.0];
        let c = [s * 0.34, 0.05, 0.10, 0.5];
        let d = [s * 0.34, 0.05, -0.03, 0.5];
        quad([a, c, d, b]);
        quad([
            c,
            [s * 0.72, 0.02, -0.06, 1.0],
            [s * 0.60, 0.02, -0.08, 1.0],
            d,
        ]);
    }
    let mesh = st.c.mesh(m);
    st.c.gull = Some((mesh, Mat::stuff(13.0, [0.7, 0.7, 0.7], [0.62, 0.63, 0.65])));
    let mut r = Seq::new(5);
    let mut r = || r.f() as f32;
    for _ in 0..7 {
        let a = [
            -14.0 + r() * 22.0,
            6.0 + r() * 6.0,
            -26.0 - r() * 18.0,
            9.0 + r() * 14.0,
        ];
        let way = if r() < 0.5 { -1.0 } else { 1.0 };
        let b = [way * (0.12 + 0.10 * r()), r() * 6.28, 1.0 + r() * 0.3, 0.0];
        st.c.gulls.push([a, b]);
    }
}
/// A thing that starts hidden.
pub fn hidden(st: &mut Stage, m: Mesh, paint: Paint, mat: Mat) -> NodeId {
    let mesh = st.c.mesh(m);
    let mut n = Node::new(mesh, paint, mat);
    n.visible = false;
    st.c.add(n)
}

//! Built sand and the tools that make it: castle meshes, a spade, a bucket that turns out towers, a flag.
use super::{env::hidden, solids::*, stage::*};
use crate::render::{Mat, MeshId, NodeId, Paint};
use crate::volume::Mesh;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::ops::Range;

/// Where a hand should be: palm centre, the way it faces, the way its fingers point, clearance.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reach {
    pub p: Vec3,
    pub f: Vec3,
    pub g: Vec3,
    pub d: f32,
}
/// What a tool wants of both hands.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hold {
    pub r: Option<Reach>,
    pub l: Option<Reach>,
    pub rate: f32,
    pub curl: Option<[f32; 5]>,
}

#[derive(Debug)]
struct Brick {
    mesh: Mesh,
    node: Option<NodeId>,
    /// where it lies in its square's own mesh
    at: Option<Range<usize>>,
    square: usize,
}
#[derive(Debug, Default)]
struct Square {
    bricks: Vec<i32>,
    node: Option<NodeId>,
    changed: Option<u64>,
}
/// Bricks that just changed are meshes of their own; once they rest they are merged, one mesh for every
/// 5 m square.
#[derive(Debug)]
struct Layer {
    k: u32,
    mat: Mat,
    bricks: HashMap<i32, Brick>,
    squares: Vec<Square>,
    keys: HashMap<(i32, i32), usize>,
    n: u64,
}
impl Layer {
    fn new(k: u32) -> Layer {
        let (sink, smooth) = if k == 1 { (0.02, 1.0) } else { (0.06, 0.6) };
        Layer {
            k,
            mat: Mat::sand(Mat::BUILT, sink, smooth),
            bricks: HashMap::new(),
            squares: vec![],
            keys: HashMap::new(),
            n: 0,
        }
    }
    fn sync(&mut self, st: &mut Stage, max: usize) {
        self.n += 1;
        for _ in 0..max {
            let id = st.s.world_mesh(self.k);
            if id < 0 {
                break;
            }
            let m = &st.s.world(self.k).mesh;
            if !self.bricks.contains_key(&id) {
                if m.i.is_empty() {
                    continue;
                }
                let key = ((m.v[0] / 5.0).floor() as i32, (m.v[2] / 5.0).floor() as i32);
                let square = *self.keys.entry(key).or_insert_with(|| {
                    self.squares.push(Square::default());
                    self.squares.len() - 1
                });
                self.squares[square].bricks.push(id);
                let b = Brick {
                    mesh: Mesh::default(),
                    node: None,
                    at: None,
                    square,
                };
                self.bricks.insert(id, b);
            }
            let Some(b) = self.bricks.get_mut(&id) else {
                continue;
            };
            b.mesh.v.clone_from(&m.v);
            b.mesh.i.clone_from(&m.i);
            if let Some(n) = b.node.take() {
                st.c.remove(n, true);
            }
            let q = &mut self.squares[b.square];
            if let (Some(r), Some(n)) = (b.at.take(), q.node) {
                let mesh = st.c.node(n).mesh;
                st.c.blank(mesh, r);
            }
            if !b.mesh.i.is_empty() {
                b.node = Some(st.c.thing(b.mesh.clone(), Paint::Sand, self.mat));
            }
            q.changed = Some(self.n);
        }
        for q in 0..self.squares.len() {
            if self.squares[q]
                .changed
                .is_some_and(|t| max > 300 || self.n - t > 50)
            {
                self.merge(st, q);
                if max <= 300 {
                    break;
                }
            }
        }
    }
    fn merge(&mut self, st: &mut Stage, q: usize) {
        let q = &mut self.squares[q];
        let mut m = Mesh::default();
        for id in &q.bricks {
            let Some(b) = self.bricks.get_mut(id) else {
                continue;
            };
            if let Some(n) = b.node.take() {
                st.c.remove(n, true);
            }
            b.at = None;
            if !b.mesh.i.is_empty() {
                let (o, from) = ((m.v.len() / 8) as u32, m.i.len());
                m.v.extend(&b.mesh.v);
                m.i.extend(b.mesh.i.iter().map(|i| i + o));
                b.at = Some(from..m.i.len());
            }
        }
        if let Some(n) = q.node.take() {
            st.c.remove(n, true);
        }
        q.changed = None;
        if !m.i.is_empty() {
            q.node = Some(st.c.thing(m, Paint::Sand, self.mat));
        }
    }
    fn clear(&mut self, st: &mut Stage) {
        let own = self.bricks.values().filter_map(|b| b.node);
        for n in own.chain(self.squares.iter().filter_map(|q| q.node)) {
            st.c.remove(n, true);
        }
        *self = Layer::new(self.k);
    }
}
#[derive(Debug)]
pub struct Castle {
    walls: Layer,
    drips: Layer,
}
impl Castle {
    pub fn new() -> Castle {
        Castle {
            walls: Layer::new(0),
            drips: Layer::new(1),
        }
    }
    /// Mesh what changed, at most `max` bricks of it now.
    pub fn sync(&mut self, st: &mut Stage, max: usize) {
        self.drips.sync(st, (max / 2).max(3));
        self.walls.sync(st, max);
    }
    pub fn clear(&mut self, st: &mut Stage) {
        self.walls.clear(st);
        self.drips.clear(st);
    }
    pub fn triangles(&self) -> usize {
        [&self.walls, &self.drips]
            .iter()
            .flat_map(|l| l.bricks.values())
            .map(|b| b.mesh.i.len() / 3)
            .sum()
    }
}
impl Default for Castle {
    fn default() -> Self {
        Castle::new()
    }
}
// ---- ready-made parts for the filmed scenes; their sand is booked as brought in ----
const DAMP: f32 = 0.45;
impl Stage {
    pub fn tower(&mut self, p: Vec3, bottom: f32, top: f32, h: f32, crenels: u32) {
        let (yaw, seed) = (self.r() * 6.0, self.r() * 60.0);
        let c = crenels as f32;
        self.s
            .solid(0, p.x, p.y, p.z, yaw, bottom, top, h, c, 0.0022, seed);
        self.s.world_solid(0.010, -1.0, DAMP);
    }
    pub fn wall(&mut self, a: Vec3, b: Vec3, h: f32, thick: f32) {
        let (d, len) = (b - a, Vec2::new(b.x - a.x, b.z - a.z).length());
        let yaw = (-d.z).atan2(d.x);
        let n = (len / 0.11).round().max(2.0);
        let y = (self.surf(a) + self.surf(b)) / 2.0 - 0.09;
        let h = h + 0.075;
        let (m, seed) = ((a + b) * 0.5, self.r() * 60.0);
        self.s
            .solid(1, m.x, y, m.z, yaw, len / 2.0, thick, h, 0.0, 0.003, seed);
        self.s.world_solid(0.010, -1.0, DAMP);
        for i in (0..n as u32).step_by(2) {
            let p = a.lerp(b, (i as f32 + 0.5) / n);
            let (w, t) = (len / n * 0.5, thick * 0.8);
            let top = y + h - 0.012;
            self.s
                .solid(1, p.x, top, p.z, yaw, w, t, 0.042, 0.0, 0.002, i as f32);
            self.s.world_solid(0.006, -1.0, DAMP);
        }
    }
    pub fn arch(&mut self, p: Vec3, w: f32, h: f32, d: f32) {
        self.s.solid(2, p.x, p.y, p.z, 0.0, w, d, h, 0.0, 0.0, 1.0);
        self.s.world_cut(0.004);
    }
    pub fn top(&self, p: Vec3, r: f32) -> f32 {
        self.s.world_top(p.x, p.z, r)
    }
}

/// Steel blade, ash shaft, D-grip. Its origin is the middle of the blade's tip, the shaft runs along y.
#[derive(Debug)]
pub struct Spade {
    node: NodeId,
    load: NodeId,
    bank: [MeshId; 3],
    pick: Option<usize>,
    pub kg: f32,
    pub wet: f32,
    p: Vec3,
    q: Quat,
    high: f32,
    on: bool,
}
impl Spade {
    pub const GRIP: f32 = 1.010;
    pub const LOW: f32 = 0.50;
    pub fn new(st: &mut Stage) -> Spade {
        let mut m = Mesh::default();
        let mut blade = sheet(0.21, 0.27, 14, 14);
        for i in 0..blade.v.len() / 8 {
            let p = at(&blade, i);
            let (x, y) = (p.x / 0.105, p.y / 0.135);
            let z = 0.020 * x.abs().powf(2.6)
                + 0.018 * sat((y + 0.2) / 1.2).powi(2)
                + 0.004 * (-x * x * 20.0).exp() * sat(y + 0.4);
            let narrow = 1.0 - 0.16 * sat(-y - 0.3);
            put(
                &mut blade,
                i,
                v(p.x * narrow, p.y + 0.022 * x * x * sat(-y), z),
            );
        }
        normals(&mut blade);
        let mut back = blade.clone();
        for v in back.v.chunks_exact_mut(8) {
            v[2] -= 0.0025;
            v[3..6].iter_mut().for_each(|n| *n = -*n);
        }
        back.i.reverse();
        let mut add = |g: &Mesh, p: [f32; 3], q: Quat, kind| {
            weld(
                &mut m,
                g,
                Mat4::from_rotation_translation(q, p.into()),
                kind,
            );
        };
        let straight = Quat::IDENTITY;
        add(&blade, [0.0, 0.135, 0.0], straight, 11.0);
        add(&back, [0.0, 0.135, 0.0], straight, 11.0);
        let shaft = cylinder(0.0150, 0.0165, 0.66, 12, 1);
        add(&shaft, [0.0, 0.62, 0.018], straight, 8.0);
        let socket = cylinder(0.0195, 0.0225, 0.15, 12, 1);
        add(&socket, [0.0, 0.315, 0.017], straight, 11.0);
        let bow = torus(0.046, 0.0105, 8, 18, PI);
        add(&bow, [0.0, 0.965, 0.018], straight, 11.0);
        let bar = cylinder(0.0125, 0.0125, 0.096, 10, 1);
        let across = Quat::from_rotation_z(FRAC_PI_2);
        add(&bar, [0.0, 1.010, 0.018], across, 8.0);
        let mat = Mat::stuff(-1.0, [0.33, 0.345, 0.36], [0.40, 0.27, 0.15]);
        let node = hidden(st, m, Paint::Sheet, mat);
        let bank = [0.0, 1.0, 2.0].map(|k| {
            st.s.ball_clear(4, 0.0068);
            let r = v(0.092, 0.112, 0.060);
            st.blob(Vec3::ZERO, r, straight, 0.70, 0.30, k * 9.3 + 2.0);
            st.s.ball_add(4, 0.012, 0.0);
            let m = st.ball_mesh(4, 0.0).unwrap_or_default();
            st.c.mesh(m)
        });
        st.s.ball_clear(4, 0.006);
        let load = hidden(st, Mesh::default(), Paint::Sand, Mat::sand(0.6, 0.0, 0.0));
        Spade {
            node,
            load,
            bank,
            pick: None,
            kg: 0.0,
            wet: 0.5,
            p: Vec3::ZERO,
            q: straight,
            high: 0.06,
            on: false,
        }
    }
    pub fn at(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.p + self.q * v(x, y, z)
    }
    pub fn place(&mut self, st: &mut Stage, tip: Vec3, grip: Vec3, face: Vec3) {
        self.q = upright(grip - tip, face);
        self.p = tip;
        st.c.node(self.node).at(tip, self.q, Vec3::ONE);
        let p = self.at(0.0, 0.135, 0.008 + self.high * 0.45);
        let s = v(1.0, 1.0, self.high / 0.12);
        st.c.node(self.load).at(p, self.q, s);
    }
    pub fn set_load(&mut self, st: &mut Stage, kg: f32, wet: f32) {
        (self.kg, self.wet) = (kg.max(0.0), wet);
        if kg > 0.02 {
            self.high = (kg / 1550.0 / (0.18 * 0.22) * 1.7).clamp(0.02, 0.12);
            let k = *self.pick.get_or_insert((st.r() * 3.0) as usize % 3);
            let n = st.c.node(self.load);
            n.mesh = self.bank[k];
            n.mat.sand.x = wet;
        }
        st.c.node(self.load).visible = self.on && kg > 0.02;
    }
    pub fn take(&mut self, st: &mut Stage) -> f32 {
        st.c.node(self.load).visible = false;
        self.pick = None;
        std::mem::take(&mut self.kg)
    }
    pub fn show(&mut self, st: &mut Stage, on: bool) {
        self.on = on;
        st.c.node(self.node).visible = on;
        st.c.node(self.load).visible = on && self.kg > 0.02;
    }
}

/// A red bucket. Its origin is the middle of its base, its open end along y.
#[derive(Debug)]
pub struct Bucket {
    node: NodeId,
    load: NodeId,
    pub kg: f32,
    pub wet: f32,
    /// full of the sea instead
    pub water: bool,
    pub p: Vec3,
    q: Quat,
    on: bool,
}
impl Bucket {
    /// radius at the rim and at the base, height
    pub const R: f32 = 0.112;
    pub const BASE: f32 = 0.088;
    pub const H: f32 = 0.190;
    /// kilograms of sand that it holds
    pub fn full() -> f32 {
        let (a, b) = (Self::R, Self::BASE);
        1550.0 * PI * Self::H / 3.0 * (a * a + a * b + b * b)
    }
    pub fn new(st: &mut Stage) -> Bucket {
        let (big, r, h) = (Self::R, Self::BASE, Self::H);
        let side = |i: usize| i as f32 / 8.0;
        let mut p = vec![
            [0.0, 0.004],
            [r - 0.004, 0.004],
            [r, 0.0],
            [r + 0.001, 0.004],
        ];
        p.extend((0..=8).map(|i| {
            let bead = if i == 7 { 0.002 } else { 0.0 };
            [lerp(r, big, side(i)) + bead, lerp(0.004, h, side(i))]
        }));
        p.extend([[big + 0.006, h], [big + 0.006, h + 0.006]]);
        p.push([big - 0.001, h + 0.005]);
        p.extend(
            (0..=8)
                .rev()
                .map(|i| [lerp(r, big, side(i)) - 0.003, lerp(0.007, h, side(i))]),
        );
        p.push([0.0, 0.007]);
        let p: Vec<Vec2> = p.into_iter().map(Vec2::from).collect();
        let mut m = Mesh::default();
        weld(&mut m, &lathe(&p, 40), Mat4::IDENTITY, 12.0);
        let handle = torus(big + 0.004, 0.0032, 6, 30, PI);
        let t =
            Mat4::from_rotation_translation(Quat::from_rotation_x(1.15), v(0.0, h - 0.006, 0.0));
        weld(&mut m, &handle, t, 11.0);
        let red = [0.50, 0.045, 0.030];
        let node = hidden(st, m, Paint::Sheet, Mat::stuff(-1.0, red, red));
        st.s.lump_mesh(20, 3.3, 0.1, 0.35, 1.0, 0.30, 1.0);
        let m = st.s.grid_mesh.clone();
        let load = hidden(st, m, Paint::Sand, Mat::sand(0.6, 0.0, 0.0));
        Bucket {
            node,
            load,
            kg: 0.0,
            wet: 0.5,
            water: false,
            p: Vec3::ZERO,
            q: Quat::IDENTITY,
            on: false,
        }
    }
    pub fn at(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.p + self.q * v(x, y, z)
    }
    pub fn place(&mut self, st: &mut Stage, p: Vec3, q: Quat) {
        (self.p, self.q) = (p, q);
        st.c.node(self.node).at(p, q, Vec3::ONE);
        let f = (self.kg / Self::full()).clamp(0.0, 1.15);
        let top = self.at(0.0, 0.012 + (Self::H - 0.012) * f, 0.0);
        let wide = Vec3::splat(lerp(Self::BASE, Self::R, f) * 0.93);
        st.c.node(self.load).at(top, q, wide);
    }
    pub fn set_load(&mut self, st: &mut Stage, kg: f32, wet: f32) {
        (self.kg, self.wet) = (kg, wet);
        let n = st.c.node(self.load);
        n.mat.sand.x = wet;
        n.visible = self.on && kg > 0.1;
    }
    pub fn take(&mut self, st: &mut Stage) -> f32 {
        st.c.node(self.load).visible = false;
        std::mem::take(&mut self.kg)
    }
    pub fn show(&mut self, st: &mut Stage, on: bool) {
        self.on = on;
        st.c.node(self.node).visible = on;
        st.c.node(self.load).visible = on && self.kg > 0.1;
    }
    /// Keeps loose sand inside while the bucket is still round it.
    pub fn hold_in(&self, st: &mut Stage, rise: f32) {
        for i in 0..16 {
            let (s, c) = (i as f32 / 16.0 * TAU).sin_cos();
            let (r, big) = (Self::BASE + 0.020, Self::R + 0.020);
            let b = self.at(c * r, 0.02, s * r);
            let t = self.at(c * big, Self::H, s * big);
            st.s.cap(b.x, b.y, b.z, t.x, t.y, t.z, 0.024, 0.0, rise, 0.0, 0.0);
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turned {
    Stands,
    Sags,
    Runs,
}
/// What a turned-out bucket leaves: damp sand stands, dry sand runs, drowned sand sags.
pub fn turn_out(st: &mut Stage, p: Vec3, yaw: f32, kg: f32, wet: f32) -> Turned {
    let (big, base, h) = (Bucket::R, Bucket::BASE, Bucket::H);
    let full = (kg / Bucket::full()).clamp(0.2, 1.05);
    if Stage::cohesion(wet) > 0.45 {
        let (r0, r1) = (big - 0.003, lerp(big, base, full) - 0.003);
        let (tall, crenels) = if full > 0.8 {
            (h * full - 0.030, 7.0)
        } else {
            (h * full, 0.0)
        };
        let seed = st.r() * 60.0;
        st.s.solid(0, p.x, p.y, p.z, yaw, r0, r1, tall, crenels, 0.0022, seed);
        let fits = 1550.0 * PI * h * full / 3.0 * (big * big + big * r1 + r1 * r1) * 1.04;
        st.s.world_solid(0.010, kg.min(fits), wet);
        return Turned::Stands;
    }
    let w = st.s.mpm_wake(p.x, p.y, p.z, 0.034);
    let k = (kg * 0.55).min(3.4);
    for i in 0..3 {
        let y = p.y + 0.056 + i as f32 * 0.034;
        st.s.mpm_ball(w, p.x, y, p.z, 0.064, k / 3.0, 0.0, -0.1, 0.0, wet);
    }
    if wet > 0.9 {
        st.s.deposit(p.x, p.z, kg - k, 0.10, 0.10, 0.0, wet, 0.8, 0.3);
        return Turned::Sags;
    }
    st.spill(p + Vec3::Y * 0.10, kg - k, 0.09, 0.35, wet);
    Turned::Runs
}

/// A paper flag on a stick, for the top of the keep.
#[derive(Debug)]
pub struct Flag {
    pole: NodeId,
    cloth: NodeId,
    rest: Vec<Vec3>,
    p: Vec3,
    /// how it leans, about x, y and z
    lean: Vec3,
    fall: f32,
    spin: Vec3,
    pub up: bool,
    pub shown: bool,
    t: f32,
}
impl Flag {
    pub fn new(st: &mut Stage) -> Flag {
        let mut m = Mesh::default();
        let stick = cylinder(0.0022, 0.0022, 0.26, 6, 1);
        weld(
            &mut m,
            &stick,
            Mat4::from_translation(v(0.0, 0.10, 0.0)),
            8.0,
        );
        let wood = Mat::stuff(-1.0, [0.40, 0.30, 0.18], [0.52, 0.40, 0.25]);
        let pole = hidden(st, m, Paint::Stuff, wood);
        const N: u32 = 9;
        let mut m = Mesh::default();
        for i in 0..=N {
            for s in [0.0, 1.0] {
                let t = i as f32 / N as f32;
                let p = v(0.004 + t * 0.115, 0.155 + s * 0.072 * (1.0 - 0.15 * t), 0.0);
                vertex(&mut m, p, Vec3::Z, [13.0, 1.0]);
            }
        }
        for i in 0..N {
            let k = i * 2;
            m.i.extend([k, k + 2, k + 1, k + 1, k + 2, k + 3]);
        }
        let rest = (0..m.v.len() / 8).map(|i| at(&m, i)).collect();
        let paper = Mat::stuff(13.0, [0.02, 0.3, 0.34], [0.82, 0.16, 0.05]);
        let cloth = hidden(st, m, Paint::Sheet, paper);
        Flag {
            pole,
            cloth,
            rest,
            p: Vec3::ZERO,
            lean: Vec3::ZERO,
            fall: 0.0,
            spin: Vec3::ZERO,
            up: false,
            shown: false,
            t: 0.0,
        }
    }
    fn show(&mut self, st: &mut Stage, on: bool) {
        self.shown = on;
        self.up = on;
        for n in [self.pole, self.cloth] {
            st.c.node(n).visible = on;
        }
    }
    pub fn plant(&mut self, st: &mut Stage, p: Vec3) {
        (self.p, self.lean, self.fall) = (p, v(0.0, 0.5, 0.04), 0.0);
        self.show(st, true);
    }
    pub fn hide(&mut self, st: &mut Stage) {
        self.show(st, false);
    }
    pub fn update(&mut self, st: &mut Stage, dt: f32) {
        if !self.shown || dt <= 0.0 {
            return;
        }
        self.t += dt;
        let p = &mut self.p;
        if self.up {
            // the sand under it is going: it settles with the top, leaning a little more each time, until
            // there is nothing to stand in
            let d = st.world_sd(*p - Vec3::Y * 0.035);
            if d > 0.004 {
                let h = st.ray(*p - Vec3::Y * 0.03, -Vec3::Y, 0.5);
                let near = h.is_some_and(|h| h.t <= 0.075 && h.built);
                if !near || st.surf(*p) > p.y - 0.05 {
                    if st.surf(*p) < p.y - 0.045 || !h.is_some_and(|h| h.built) {
                        self.up = false;
                        self.spin = v(2.2, 0.0, 1.2);
                    }
                } else {
                    p.y -= d.min(dt * 0.22);
                    self.lean.z += dt * 0.12;
                    self.lean.x += dt * 0.07;
                }
            }
        } else {
            let held = st.world_sd(*p - Vec3::Y * 0.02) < 0.0;
            let g = (st.surf(*p) + 0.012).max(if held { p.y } else { -9.0 });
            let w = st.depth(*p);
            if p.y > g + w * 0.9 {
                self.fall -= 9.8 * dt;
                p.y += self.fall * dt;
                self.lean += self.spin * dt;
            } else {
                self.fall = 0.0;
                p.y = g + w * 0.9;
                self.lean.x = lerp(self.lean.x, 1.5, ease(dt, 5.0));
                if w > 0.015 {
                    let f = st.s.sea_probe(p.x, p.z);
                    p.x = (p.x + f.u * dt * 0.8).clamp(-12.0, 12.0);
                    p.z += f.w * dt * 0.8;
                }
            }
        }
        let q = xyz(self.lean.x, self.lean.y, self.lean.z);
        for n in [self.pole, self.cloth] {
            st.c.node(n).at(self.p, q, Vec3::ONE);
        }
        let mesh = st.c.node(self.cloth).mesh;
        let m = st.c.edit(mesh);
        for (i, r) in self.rest.iter().enumerate() {
            let x = r.x;
            let y = r.y - x * x * 0.9 * (0.5 + 0.5 * (self.t * 1.7).sin());
            let z = (x * 60.0 - self.t * 11.0).sin() * x * 0.14;
            put(m, i, v(x, y, z));
        }
    }
}

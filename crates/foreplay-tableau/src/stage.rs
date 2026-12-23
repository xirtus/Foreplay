// SPDX-License-Identifier: MPL-2.0
//! The lit scene as the painter sees it.

use bevy_math::{Vec2, Vec3, vec3};

/// One thing in the scene: triangles of one colour that belong to one piece of glass or paint.
#[derive(Debug, Clone, Default)]
pub struct Thing {
    /// Positions, metres.
    pub at: Vec<Vec3>,
    /// Normals; worked out from the triangles if empty.
    pub normals: Vec<Vec3>,
    /// Own colour of each corner; empty for all white.
    pub tint: Vec<Vec3>,
    /// Where on the cloth each corner lies, metres; for woven patterns. May be empty.
    pub on: Vec<Vec2>,
    /// Triangles.
    pub tris: Vec<[u32; 3]>,
    /// Which piece it belongs to; pieces of different numbers are leaded apart.
    pub piece: u16,
    /// What it is made of, for the painter.
    pub stuff: u8,
    /// Whether both sides show.
    pub both: bool,
}

impl Thing {
    /// Smooth normals.
    pub fn smooth(&mut self) {
        self.normals = normals(&self.at, &self.tris);
    }
    /// Moves everything.
    #[must_use]
    pub fn moved(mut self, f: impl Fn(Vec3) -> Vec3, turn: impl Fn(Vec3) -> Vec3) -> Self {
        self.at.iter_mut().for_each(|p| *p = f(*p));
        self.normals.iter_mut().for_each(|n| *n = turn(*n));
        self
    }
}

/// Smooth normals of a mesh.
#[must_use]
pub fn normals(at: &[Vec3], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; at.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| at[i as usize]);
        let f = (b - a).cross(c - a);
        t.iter().for_each(|i| n[*i as usize] += f);
    }
    n.into_iter().map(|n| n.normalize_or(Vec3::Y)).collect()
}

/// Where the painter stands and how much he sees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eye {
    /// Middle of the picture.
    pub at: Vec3,
    /// From there to the painter.
    pub from: Vec3,
    /// How far away he stands, metres.
    pub far: f32,
    /// Height of the picture at its middle, metres.
    pub high: f32,
    /// Dots across and down.
    pub size: [usize; 2],
}

/// The light: where the lamp hangs and how much comes from all round.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Light {
    /// Towards the lamp.
    pub lamp: Vec3,
    /// Strength of the lamp.
    pub key: f32,
    /// Strength of the light of the sky.
    pub sky: f32,
    /// A small light among the things: where it is and how far it reaches, metres.
    pub glow: Option<(Vec3, f32)>,
}

/// What lies under one dot of the picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dot {
    /// Light on it, 0 to about 1.
    pub light: f32,
    /// How open it lies to the sky, 0 to 1.
    pub open: f32,
    /// Own colour.
    pub tint: Vec3,
    /// Which way it faces, seen by the painter: x right, y up, z to him.
    pub face: Vec3,
    /// Distance from the painter, metres.
    pub depth: f32,
    /// Piece, 0 for none.
    pub piece: u16,
    /// Stuff.
    pub stuff: u8,
    /// Place on the cloth.
    pub on: Vec2,
}

impl Dot {
    /// Nothing there.
    pub const NONE: Self = Self { light: 0.0, open: 1.0, tint: Vec3::ONE, face: Vec3::Z, depth: f32::MAX, piece: 0, stuff: 0, on: Vec2::ZERO };
}

/// The whole picture.
#[derive(Debug, Clone)]
pub struct View {
    /// Dots across and down.
    pub size: [usize; 2],
    /// Row by row from the top.
    pub dots: Vec<Dot>,
}

struct Camera {
    o: Vec3,
    x: Vec3,
    y: Vec3,
    z: Vec3,
    far: f32,
    k: f32,
    size: [usize; 2],
}

impl Camera {
    fn new(e: &Eye) -> Self {
        let z = e.from.normalize_or(Vec3::Z);
        let x = Vec3::Y.cross(z).normalize_or(Vec3::X);
        Self { o: e.at, x, y: z.cross(x), z, far: e.far, k: e.size[1] as f32 / e.high, size: e.size }
    }
    /// Dot and distance.
    fn see(&self, p: Vec3) -> Vec3 {
        let d = p - self.o;
        let far = self.far - d.dot(self.z);
        let k = self.k * if self.far > 500.0 { 1.0 } else { self.far / far.max(0.05) };
        vec3(self.size[0] as f32 * 0.5 + d.dot(self.x) * k, self.size[1] as f32 * 0.5 - d.dot(self.y) * k, far)
    }
}

fn cut(n: usize, of: usize) -> usize {
    n.div_ceil(of).max(1)
}

fn hands() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Draws triangles into rows `rows`, calling `put(dot, distance, corner weights)` where nearer.
fn draw(p: [Vec3; 3], wide: usize, rows: std::ops::Range<usize>, mut put: impl FnMut(usize, f32, [f32; 3])) {
    let lo = p[0].min(p[1]).min(p[2]);
    let hi = p[0].max(p[1]).max(p[2]);
    if hi.x < 0.0 || lo.x > wide as f32 || hi.y < rows.start as f32 || lo.y > rows.end as f32 || lo.z < 0.05 {
        return;
    }
    let area = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[1].y - p[0].y) * (p[2].x - p[0].x);
    if area.abs() < 1e-9 {
        return;
    }
    let (y0, y1) = ((lo.y - 0.5).ceil().max(rows.start as f32) as usize, ((hi.y - 0.5).floor() + 1.0).clamp(0.0, rows.end as f32) as usize);
    let (x0, x1) = ((lo.x - 0.5).ceil().max(0.0) as usize, ((hi.x - 0.5).floor() + 1.0).clamp(0.0, wide as f32) as usize);
    let inv = 1.0 / area;
    for y in y0..y1 {
        for x in x0..x1 {
            let (a, b) = (x as f32 + 0.5, y as f32 + 0.5);
            let u = ((p[1].x - a) * (p[2].y - b) - (p[1].y - b) * (p[2].x - a)) * inv;
            let v = ((p[2].x - a) * (p[0].y - b) - (p[2].y - b) * (p[0].x - a)) * inv;
            let w = 1.0 - u - v;
            if u >= 0.0 && v >= 0.0 && w >= 0.0 {
                put((y - rows.start) * wide + x, u * p[0].z + v * p[1].z + w * p[2].z, [u, v, w]);
            }
        }
    }
}

/// Distances from a lamp far away.
struct Shade {
    cam: Camera,
    deep: Vec<f32>,
}

impl Shade {
    fn new(things: &[Thing], towards: Vec3, mid: Vec3, reach: f32, n: usize) -> Self {
        let cam = Camera::new(&Eye { at: mid, from: towards, far: 1000.0, high: 2.0 * reach, size: [n, n] });
        let mut deep = vec![f32::MAX; n * n];
        for t in things {
            let p: Vec<Vec3> = t.at.iter().map(|p| cam.see(*p)).collect();
            for t in &t.tris {
                draw(t.map(|i| p[i as usize]), n, 0..n, |i, d, _| deep[i] = deep[i].min(d));
            }
        }
        Self { cam, deep }
    }
    /// How much of the lamp reaches a point, looked up over `r` dots each way.
    fn lit(&self, p: Vec3, slack: f32, r: i32) -> f32 {
        let q = self.cam.see(p);
        let n = self.cam.size[0] as i32;
        let f = Vec2::new(q.x - 0.5, q.y - 0.5);
        let (i, j) = (f.x.floor() as i32, f.y.floor() as i32);
        let (u, v) = (f.x - i as f32, f.y - j as f32);
        let at = |x: i32, y: i32| if x < 0 || y < 0 || x >= n || y >= n { 1.0 } else { f32::from(u8::from(self.deep[(y * n + x) as usize] > q.z - slack)) };
        let (mut sum, mut all) = (0.0, 0.0);
        for y in -r..=r + 1 {
            for x in -r..=r + 1 {
                let edge = |k: i32, t: f32| {
                    if k == -r {
                        1.0 - t
                    } else if k == r + 1 {
                        t
                    } else {
                        1.0
                    }
                };
                let w = edge(x, u) * edge(y, v);
                sum += w * at(i + x, j + y);
                all += w;
            }
        }
        sum / all
    }
}

/// Lights the things and shows them to the painter.
#[must_use]
pub fn look(things: &[Thing], eye: &Eye, light: &Light) -> View {
    let cam = Camera::new(eye);
    let [w, h] = eye.size;
    let none = Dot::NONE;
    // corners of the hit triangles, kept until the light is known
    let seen: Vec<Vec<Vec3>> = things.iter().map(|t| t.at.iter().map(|p| cam.see(*p)).collect()).collect();
    let n = hands();
    let rows = cut(h, n * 3);
    let mut dots = vec![none; w * h];
    let mut spots = vec![(Vec3::ZERO, Vec3::Z); w * h];
    std::thread::scope(|s| {
        for (k, (dots, spots)) in dots.chunks_mut(rows * w).zip(spots.chunks_mut(rows * w)).enumerate() {
            let (seen, cam) = (&seen, &cam);
            s.spawn(move || {
                let from = k * rows;
                let to = from + dots.len() / w;
                for (t, p) in things.iter().zip(seen) {
                    for tri in &t.tris {
                        let c = tri.map(|i| i as usize);
                        draw(c.map(|i| p[i]), w, from..to, |i, d, b| {
                            if d < dots[i].depth {
                                let mix = |v: &[Vec3]| v[c[0]] * b[0] + v[c[1]] * b[1] + v[c[2]] * b[2];
                                let at = mix(&t.at);
                                let mut n = if t.normals.is_empty() { (t.at[c[1]] - t.at[c[0]]).cross(t.at[c[2]] - t.at[c[0]]) } else { mix(&t.normals) }.normalize_or(Vec3::Y);
                                let to_eye = cam.o + cam.z * cam.far - at;
                                if t.both && n.dot(to_eye) < 0.0 {
                                    n = -n;
                                }
                                spots[i] = (at, n);
                                dots[i] = Dot {
                                    depth: d,
                                    tint: if t.tint.is_empty() { Vec3::ONE } else { mix(&t.tint) },
                                    face: vec3(n.dot(cam.x), n.dot(cam.y), n.dot(cam.z)),
                                    piece: t.piece,
                                    stuff: t.stuff,
                                    on: if t.on.is_empty() { Vec2::ZERO } else { t.on[c[0]] * b[0] + t.on[c[1]] * b[1] + t.on[c[2]] * b[2] },
                                    ..none
                                };
                            }
                        });
                    }
                }
            });
        }
    });
    // lamps: one bright, many faint ones all over the sky
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    for (d, (p, _)) in dots.iter().zip(&spots) {
        if d.piece > 0 {
            (lo, hi) = (lo.min(*p), hi.max(*p));
        }
    }
    if lo.x > hi.x {
        return View { size: eye.size, dots };
    }
    let (mid, reach) = ((lo + hi) * 0.5, (hi - lo).length() * 0.5 + 0.05);
    let lamp = light.lamp.normalize_or(Vec3::Y);
    const SKY: usize = 72;
    let ways: Vec<Vec3> = (0..SKY)
        .map(|i| {
            // even over the ball, those from below left out
            let y = 1.0 - (i as f32 + 0.5) / SKY as f32 * 1.35;
            let a = i as f32 * 2.399_963;
            let r = (1.0 - y * y).max(0.0).sqrt();
            vec3(r * a.cos(), y, r * a.sin())
        })
        .collect();
    let maps: Vec<Shade> = std::thread::scope(|s| {
        let run: Vec<_> = (0..n)
            .map(|k| {
                let ways = &ways;
                s.spawn(move || ways.iter().enumerate().skip(k).step_by(n).map(|(i, d)| (i, Shade::new(things, *d, mid, reach, 1024))).collect::<Vec<_>>())
            })
            .collect();
        let key = s.spawn(move || Shade::new(things, lamp, mid, reach, 4096));
        let mut all: Vec<(usize, Shade)> = run.into_iter().flat_map(|r| r.join().expect("a lamp went out")).collect();
        all.sort_by_key(|m| m.0);
        all.push((SKY, key.join().expect("the lamp went out")));
        all.into_iter().map(|m| m.1).collect()
    });
    let slack = reach / 1024.0;
    std::thread::scope(|s| {
        for (dots, spots) in dots.chunks_mut(rows * w).zip(spots.chunks(rows * w)) {
            let (maps, ways) = (&maps, &ways);
            s.spawn(move || {
                for (d, (p, n)) in dots.iter_mut().zip(spots).filter(|(d, _)| d.piece > 0) {
                    let (mut sky, mut all, mut open) = (0.0, 0.0, 0.0);
                    for (m, way) in maps.iter().zip(ways) {
                        let c = n.dot(*way);
                        if c > 0.02 {
                            // light from in front of the picture counts for more than from behind
                            let w = c * (1.0 + 0.6 * way.z);
                            let l = m.lit(*p + *n * slack * 1.5, slack * 1.6, 0);
                            sky += w * l * (0.55 + 0.45 * way.y);
                            open += w * l;
                            all += w;
                        }
                    }
                    let c = n.dot(lamp);
                    let key = if c > 0.0 { c * maps[SKY].lit(*p + *n * 0.003, 0.004, 1) } else { 0.0 };
                    d.open = open / f32::max(all, 1e-3);
                    d.light = light.key * key + light.sky * sky / f32::max(all, 1e-3);
                    if let Some((at, reach)) = light.glow {
                        let to = at - *p;
                        let near = to.length() / reach;
                        d.light += (0.25 + 0.75 * n.dot(to.normalize_or(Vec3::Y))).max(0.0) * d.open.sqrt() / (1.0 + 4.0 * near * near);
                    }
                }
            });
        }
    });
    View { size: eye.size, dots }
}

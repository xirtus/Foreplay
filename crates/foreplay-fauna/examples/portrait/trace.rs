//! A small path tracer: one sun, a soft sky, a lens, on the processor.

use crate::eye::{Met, SIGHT, Sight, mirrors};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy)]
pub struct Corner {
    pub p: Vec3,
    pub n: Vec3,
    pub colour: Vec3,
    pub uv: Vec2,
}

#[derive(Clone, Copy)]
pub struct Tri {
    pub c: [Corner; 3],
    pub kind: u16,
}

/// What light finds at a point.
#[derive(Clone, Copy)]
pub struct Matter {
    pub colour: Vec3,
    /// Light that goes through and spreads on the other side.
    pub through: Vec3,
    pub rough: f32,
    pub gloss: f32,
    pub n: Vec3,
    /// Thin layers in it mirror this wavelength, in nanometres, seen straight
    /// on, and shorter ones aslant; and how strongly. 0 for none. Below 0 the
    /// second is the share of it that is silver, crystals which mirror every
    /// wavelength through the dye `colour`, and the first how far they turn
    /// blue aslant.
    pub film: Vec2,
}

impl Matter {
    /// How much of each colour it mirrors, where light and eye both stand at
    /// `cos` from its face.
    fn mirror(&self, cos: f32) -> Vec3 {
        // Rough things do not turn to mirrors at their edges.
        let edge = (1.0 - self.rough - self.gloss).max(0.0);
        let plain = self.gloss + edge * (1.0 - cos).clamp(0.0, 1.0).powi(5);
        if self.film.y == 0.0 {
            return Vec3::splat(plain);
        }
        if self.film.y < 0.0 {
            let slant = (1.0 - cos).clamp(0.0, 1.0) * self.film.x;
            let turn = vec3(1.0 - 0.75 * slant, 1.0 + 0.10 * slant, 1.0 + 0.90 * slant);
            let silver = self.colour * turn;
            let edge = silver + (Vec3::ONE - silver).max(Vec3::ZERO) * (1.0 - cos).max(0.0).powi(5);
            return Vec3::splat(plain).lerp(edge, -self.film.y);
        }
        // Light bends far into the layers of pigment, so the shift stays small.
        let peak = self.film.x * (1.0 - (1.0 - cos * cos).max(0.0) / 5.5).sqrt();
        // What screen colours a band of 90 nm at that peak gives.
        let bell = |at: f32, wide: f32| (-((peak - at) / wide).powi(2)).exp();
        let band = vec3(
            bell(628.0, 52.0) + 0.55 * bell(700.0, 45.0),
            0.80 * bell(538.0, 38.0),
            0.85 * bell(462.0, 34.0) + 0.07 * bell(680.0, 34.0),
        );
        Vec3::splat(plain) + band * self.film.y
    }
}

struct Node {
    low: Vec3,
    high: Vec3,
    /// A leaf holds `count` triangles from `at`; a branch its right child.
    at: u32,
    count: u32,
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ z >> 31) >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn disc(&mut self) -> Vec2 {
        let (r, a) = (self.next().sqrt(), self.next() * TAU);
        vec2(a.cos(), a.sin()) * r
    }
}

pub struct Hit {
    pub t: f32,
    pub tri: u32,
    pub u: f32,
    pub v: f32,
}

pub type Water<'a> = dyn Fn(Vec3, f32) -> (Vec3, Vec3) + Sync + 'a;

/// The first thing on a ray.
struct Found {
    t: f32,
    m: Matter,
    p: Vec3,
    face: Vec3,
    /// Which eye, if it is one.
    eye: Option<(usize, Met)>,
}

pub struct Scene<'a> {
    pub tris: Vec<Tri>,
    eyes: Vec<Sight>,
    nodes: Vec<Node>,
    /// The matter at this place of this kind; none lets the ray pass.
    /// The last number is the width of a pixel there.
    pub matter: &'a (dyn Fn(u16, &Corner, bool, f32) -> Option<Matter> + Sync),
    /// Light from far away, for bounces.
    pub sky: &'a (dyn Fn(Vec3) -> Vec3 + Sync),
    /// And what the camera sees there, out of focus.
    pub backdrop: &'a (dyn Fn(Vec3) -> Vec3 + Sync),
    pub sun: Vec3,
    pub sunlight: Vec3,
    /// Half its width, as a tangent.
    pub sun_size: f32,
    /// What water leaves of the light on its way to the eye, and what it
    /// adds, for a direction and a length.
    pub water: Option<&'a Water<'a>>,
    /// Whether all of it lies under water, where the clear front of an eye
    /// hardly mirrors.
    pub under: bool,
    /// Round lamps far away, not in `sky`: the way to each, the cosine of half
    /// its width, and how bright it is.
    pub lamps: Vec<(Vec3, f32, Vec3)>,
    /// A bright cloud that only an eye is wet enough to mirror: the way to it
    /// and how bright it is.
    pub cloud: Option<(Vec3, f32)>,
    /// How many triangles and nodes stay when the others are changed.
    still: Option<(usize, usize)>,
    /// Which pixels are drawn; the others keep what is given here.
    pub only: Option<(Vec<bool>, Vec<Vec3>)>,
    /// How far all that stays goes past the camera while its shutter is open: what goes along
    /// with the camera is sharp, and the ground under it is not.
    pub passes: Vec3,
}

thread_local! {
    /// When in the exposure this ray is, from -0.5 to 0.5.
    static WHEN: std::cell::Cell<f32> = const { std::cell::Cell::new(0.0) };
}

/// Where a photograph was taken from, as `tools/overlay.py` found it: `FROM` is
/// what is right in it, what is up, the middle of the picture, its height
/// there, and how far off the camera stood. Any animal's picture can be drawn
/// from there.
struct From {
    right: Vec3,
    up: Vec3,
    to: Vec3,
    high: f32,
    far: f32,
}

impl From {
    fn asked() -> Option<Self> {
        let said = std::env::var("FROM").ok()?;
        let n: Vec<f32> = said
            .split(',')
            .map(|v| v.parse().expect("a number in FROM"))
            .collect();
        assert_eq!(n.len(), 11, "FROM has eleven numbers");
        Some(Self {
            right: vec3(n[0], n[1], n[2]),
            up: vec3(n[3], n[4], n[5]),
            to: vec3(n[6], n[7], n[8]),
            high: n[9],
            far: n[10],
        })
    }
    fn ahead(&self) -> Vec3 {
        self.up.cross(self.right)
    }
}

pub struct Lens {
    pub eye: Vec3,
    pub to: Vec3,
    /// Height of the picture over the distance to it.
    pub view: f32,
    /// Radius of the opening, and how far off it is sharp.
    pub open: f32,
    pub focus: f32,
}

/// Places in the picture, right of and above its middle in heights of it, and
/// what to say of the place in space that lies there.
type Asked = (Vec<[f32; 2]>, Box<dyn Fn(Vec3) -> String + Send + Sync>);
pub static ASKED: std::sync::OnceLock<Asked> = std::sync::OnceLock::new();

/// With `BARE=1` a picture shows only the colour of things, without light.
fn bare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BARE").is_some())
}

/// Rows of numbers from the environment: `1,2;3,4`.
fn said(name: &str) -> Vec<Vec<f32>> {
    let Ok(all) = std::env::var(name) else {
        return Vec::new();
    };
    let row = |r: &str| r.split(',').map(|v| v.parse().expect("a number")).collect();
    all.split(';').map(row).collect()
}

impl Lens {
    /// Ahead, to the right, and up.
    pub fn axes(&self) -> (Vec3, Vec3, Vec3) {
        let ahead = (self.to - self.eye).normalize();
        let high = said("SHOT")
            .first()
            .map_or(Vec3::Y, |n| vec3(n[6], n[7], n[8]));
        let right = ahead.cross(high).normalize();
        (ahead, right, right.cross(ahead))
    }
}

impl<'a> Scene<'a> {
    pub fn build(mut self) -> Self {
        self.eyes = self
            .tris
            .extract_if(.., |t| t.kind == SIGHT)
            .map(|t| Sight::new(&t))
            .collect();
        let n = self.tris.len();
        let boxes: Vec<(Vec3, Vec3)> = self
            .tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.c.map(|c| c.p);
                (a.min(b).min(c), a.max(b).max(c))
            })
            .collect();
        let mut order: Vec<u32> = (0..n as u32).collect();
        self.nodes = Vec::with_capacity(n);
        split(&mut self.nodes, &boxes, &mut order, 0);
        self.tris = order.iter().map(|&i| self.tris[i as usize]).collect();
        self
    }

    pub fn new(
        tris: Vec<Tri>,
        matter: &'a (dyn Fn(u16, &Corner, bool, f32) -> Option<Matter> + Sync),
        sky: &'a (dyn Fn(Vec3) -> Vec3 + Sync),
        backdrop: &'a (dyn Fn(Vec3) -> Vec3 + Sync),
        (sun, sunlight, sun_size): (Vec3, Vec3, f32),
    ) -> Self {
        Self {
            tris,
            eyes: Vec::new(),
            nodes: Vec::new(),
            matter,
            sky,
            backdrop,
            sun: sun.normalize(),
            sunlight,
            sun_size,
            water: None,
            under: false,
            lamps: Vec::new(),
            cloud: None,
            still: None,
            only: None,
            passes: Vec3::ZERO,
        }
        .build()
    }

    /// Puts these in the place of those given the last time, beside all that it
    /// was made with, which is sorted only once: for the pictures of a film.
    #[allow(dead_code, reason = "not every picture moves")]
    pub fn change(&mut self, mut parts: Vec<Vec<Tri>>) {
        let shift = |nodes: &mut [Node], by: u32| nodes.iter_mut().filter(|n| n.count == 0).for_each(|n| n.at += by);
        let (tris, nodes) = *self.still.get_or_insert_with(|| {
            // Room for one more above the first.
            shift(&mut self.nodes, 1);
            let top = Node { low: Vec3::ZERO, high: Vec3::ZERO, at: 0, count: 0 };
            self.nodes.insert(0, top);
            (self.tris.len(), self.nodes.len())
        });
        self.tris.truncate(tris);
        self.nodes.truncate(nodes);
        self.eyes = parts.iter_mut().flat_map(|p| p.extract_if(.., |t| t.kind == SIGHT)).map(|t| Sight::new(&t)).collect();
        parts.retain(|p| !p.is_empty());
        let sorted: Vec<(Vec<Node>, Vec<Tri>)> = std::thread::scope(|s| {
            let hands: Vec<_> = parts
                .iter()
                .map(|p| {
                    s.spawn(move || {
                        let boxes: Vec<(Vec3, Vec3)> = p.iter().map(|t| t.c.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), c| (a.min(c.p), b.max(c.p)))).collect();
                        let mut order: Vec<u32> = (0..p.len() as u32).collect();
                        let mut nodes = Vec::with_capacity(p.len());
                        split(&mut nodes, &boxes, &mut order, 0);
                        (nodes, order.iter().map(|&i| p[i as usize]).collect())
                    })
                })
                .collect();
            hands.into_iter().map(|h| h.join().expect("a thread stopped")).collect()
        });
        // Each branch holds one part on its left and all that follow on its right.
        let mut branches = vec![0];
        let last = sorted.len() - 1;
        for (i, (mut own, faces)) in sorted.into_iter().enumerate() {
            let me = *branches.last().expect("the top is there");
            self.nodes[me].at = self.nodes.len() as u32;
            if i < last {
                branches.push(self.nodes.len());
                self.nodes.push(Node { low: Vec3::ZERO, high: Vec3::ZERO, at: 0, count: 0 });
            }
            let (node, tri) = (self.nodes.len() as u32, self.tris.len() as u32);
            own.iter_mut().for_each(|n| n.at += if n.count == 0 { node } else { tri });
            self.nodes.extend(own);
            self.tris.extend(faces);
        }
        for me in branches.into_iter().rev() {
            let (l, r) = (&self.nodes[me + 1], &self.nodes[self.nodes[me].at as usize]);
            let hull = (l.low.min(r.low), l.high.max(r.high));
            (self.nodes[me].low, self.nodes[me].high) = hull;
        }
    }

    fn corner(&self, h: &Hit) -> (Corner, Vec3) {
        let t = &self.tris[h.tri as usize].c;
        let w = 1.0 - h.u - h.v;
        let mix = |f: fn(&Corner) -> Vec3| f(&t[0]) * w + f(&t[1]) * h.u + f(&t[2]) * h.v;
        let c = Corner {
            p: mix(|c| c.p),
            n: mix(|c| c.n).normalize_or(Vec3::Y),
            colour: mix(|c| c.colour),
            uv: t[0].uv * w + t[1].uv * h.u + t[2].uv * h.v,
        };
        (
            c,
            (t[1].p - t[0].p).cross(t[2].p - t[0].p).normalize_or(c.n),
        )
    }

    /// What is outside of the eyes bends light like this.
    fn outside(&self) -> f32 {
        if self.under || self.water.is_some() {
            1.334
        } else {
            1.0
        }
    }

    /// The first thing on the way that is really there.
    fn cast(&self, from: Vec3, d: Vec3, far: f32, fine: f32) -> Option<Found> {
        let mut eye: Option<(usize, Met)> = None;
        for (i, s) in self.eyes.iter().enumerate() {
            if let Some(m) = s.meet(from, d, eye.map_or(far, |e| e.1.t)) {
                eye = Some((i, m));
            }
        }
        let far = eye.map_or(far, |e| e.1.t);
        let mut start = 0.0;
        for _ in 0..64 {
            let Some(h) = self.nearest(from, d, start, far) else {
                break;
            };
            let (c, face) = self.corner(&h);
            let front = face.dot(d) < 0.0;
            let kind = self.tris[h.tri as usize].kind;
            if let Some(m) = (self.matter)(kind, &c, front, fine * h.t) {
                let stays = self.still.is_some_and(|s| (h.tri as usize) < s.0);
                return Some(Found {
                    t: h.t,
                    m,
                    p: if stays { c.p + self.passes * WHEN.get() } else { c.p },
                    face: if front { face } else { -face },
                    eye: None,
                });
            }
            start = h.t * 1.000_01 + 1e-5;
        }
        // Wet, white or clear.
        eye.map(|(i, m)| Found {
            t: m.t,
            m: Matter {
                colour: Vec3::ZERO,
                through: Vec3::ZERO,
                rough: if m.clear { 0.09 } else { 0.22 },
                gloss: mirrors(1.0, self.outside()).max(0.004),
                n: m.n,
                film: Vec2::ZERO,
            },
            p: from + d * m.t,
            face: m.n,
            eye: Some((i, m)),
        })
    }

    fn nearest(&self, from: Vec3, d: Vec3, start: f32, far: f32) -> Option<Hit> {
        let mut best = Hit {
            t: far,
            tri: u32::MAX,
            u: 0.0,
            v: 0.0,
        };
        if self.still.is_some() && self.passes != Vec3::ZERO {
            // What stays is right behind the first branch, what moves on its other side.
            self.search(1, from - self.passes * WHEN.get(), d, start, &mut best);
            self.search(self.nodes[0].at, from, d, start, &mut best);
        } else {
            self.search(0, from, d, start, &mut best);
        }
        (best.tri != u32::MAX).then_some(best)
    }

    fn search(&self, root: u32, from: Vec3, d: Vec3, start: f32, best: &mut Hit) {
        let inv = d.recip();
        let mut stack = [root; 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let i = stack[top] as usize;
            let node = &self.nodes[i];
            let (a, b) = ((node.low - from) * inv, (node.high - from) * inv);
            let near = a.min(b).max_element().max(start);
            if near > a.max(b).min_element().min(best.t) {
                continue;
            }
            if node.count == 0 {
                let (l, r) = (i as u32 + 1, node.at);
                let mid = |n: u32| {
                    let n = &self.nodes[n as usize];
                    ((n.low + n.high) * 0.5 - from).dot(d)
                };
                let (x, y) = if mid(l) < mid(r) { (r, l) } else { (l, r) };
                stack[top] = x;
                stack[top + 1] = y;
                top += 2;
                continue;
            }
            for k in node.at..node.at + node.count {
                let c = &self.tris[k as usize].c;
                let (e, g) = (c[1].p - c[0].p, c[2].p - c[0].p);
                let p = d.cross(g);
                let det = e.dot(p);
                if det.abs() < 1e-12 {
                    continue;
                }
                let s = (from - c[0].p) / det;
                let u = s.dot(p);
                let q = s.cross(e);
                let v = d.dot(q);
                let t = g.dot(q);
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > start && t < best.t {
                    *best = Hit { t, tri: k, u, v };
                }
            }
        }
    }

    /// How much of the sun gets here, through thin things too.
    fn sunny(&self, from: Vec3, d: Vec3) -> f32 {
        let (mut from, mut left) = (from, 1.0);
        for _ in 0..5 {
            let Some(met) = self.cast(from, d, 1e6, 0.0) else {
                return left;
            };
            // Only the palest hair lets enough through to matter.
            let through = met.m.through.max_element();
            if through < 0.25 {
                return 0.0;
            }
            left *= (1.45 * through).min(0.85);
            from = met.p + d * 1e-4;
        }
        0.0
    }

    fn trace(&self, mut from: Vec3, mut d: Vec3, fine: f32, rng: &mut Rng) -> Vec3 {
        let (mut sum, mut left) = (Vec3::ZERO, Vec3::ONE);
        // Whether the lamps are still to be added if the ray finds one.
        let mut finds = false;
        let mut wet = false;
        for bounce in 0..7 {
            let Some(found) = self.cast(from, d, 1e6, if bounce == 0 { fine } else { 0.0 }) else {
                sum += left
                    * if bounce == 0 {
                        (self.backdrop)(d)
                    } else {
                        let lamps = self.lamps.iter().filter(|l| finds && l.0.dot(d) > l.1);
                        let cloud = self.cloud.filter(|_| wet).map_or(Vec3::ZERO, |(way, glow)| {
                            let near = (way.dot(d) - 0.90) / 0.04;
                            Vec3::splat(glow * near.clamp(0.0, 1.0))
                        });
                        (self.sky)(d) + cloud + lamps.map(|l| l.2).sum::<Vec3>()
                    };
                break;
            };
            if let (0, Some(water)) = (bounce, self.water) {
                let (stays, adds) = water(d, found.t);
                (left, sum) = (stays, adds);
            }
            let Found {
                mut m,
                p,
                face,
                mut eye,
                ..
            } = found;
            if let Some((i, met)) = &eye {
                let (white, haze) = self.eyes[*i].white(met);
                if rng.next() < haze {
                    m.colour = white;
                    eye = None;
                }
            }
            if bare() {
                return m.colour;
            }
            let mut n = if m.n.dot(face) < 0.0 { -m.n } else { m.n };
            if n.dot(d) > -0.02 {
                n = (n - d * (n.dot(d) + 0.02)).normalize();
            }
            let off = 1e-4 * (1.0 + p.length() * 0.01);
            let (side, up) = basis(self.sun);
            let j = rng.disc() * self.sun_size;
            let sun = (self.sun + side * j.x + up * j.y).normalize();
            let lights = |sun: Vec3| {
                let facing = n.dot(sun);
                if facing > 0.0 && face.dot(sun) > 0.0 {
                    let half = (sun - d).normalize();
                    let (nh, nv) = (n.dot(half).max(0.0), (-n.dot(d)).max(0.02));
                    let a2 = m.rough.powi(4).max(1e-5);
                    let k = nh * nh * (a2 - 1.0) + 1.0;
                    let fresnel = m.mirror(half.dot(sun));
                    let g = m.rough * m.rough * 0.5;
                    let vis = 0.25 / ((facing * (1.0 - g) + g) * (nv * (1.0 - g) + g));
                    let shine = fresnel * (a2 / (PI * k * k) * vis);
                    (m.colour / PI * (Vec3::ONE - fresnel) + shine.min(Vec3::splat(40.0))) * facing
                } else if face.dot(sun) < 0.0 {
                    m.through / PI * facing.abs().max(0.05)
                } else {
                    Vec3::ZERO
                }
            };
            let lit = lights(sun);
            if lit.max_element() > 1e-4 {
                let out = if face.dot(sun) > 0.0 { face } else { -face };
                sum += left * lit * self.sunlight * self.sunny(p + out * off, sun);
            }
            finds = found.eye.is_some();
            wet = finds || m.rough < 0.05;
            if !finds && !self.lamps.is_empty() {
                // One place on one of the lamps.
                let many = self.lamps.len();
                let (way, edge, bright) =
                    self.lamps[((rng.next() * many as f32) as usize).min(many - 1)];
                let (cos, a) = (1.0 - rng.next() * (1.0 - edge), rng.next() * TAU);
                let sin = (1.0 - cos * cos).max(0.0).sqrt();
                let (side, up) = basis(way);
                let to = side * (sin * a.cos()) + up * (sin * a.sin()) + way * cos;
                let lit = lights(to);
                if lit.max_element() > 1e-4 {
                    let out = if face.dot(to) > 0.0 { face } else { -face };
                    let size = TAU * (1.0 - edge) * many as f32;
                    sum += left * lit * bright * size * self.sunny(p + out * off, to);
                }
            }
            // On to the next: a gleam, through, or back.
            let fresnel = if found.eye.is_some() {
                Vec3::splat(mirrors(-n.dot(d), self.outside()).max(0.002))
            } else {
                m.mirror(-n.dot(d))
            };
            let gleam = fresnel.max_element() * (1.0 - 0.6 * m.rough);
            // Of a black thing the gleam is most of what there is to see.
            let dull = m.colour.max_element() + m.through.max_element();
            let shiny = if eye.is_some() {
                // Behind the gleam of an eye lies the iris: most rays go there.
                gleam.clamp(0.15, 0.9)
            } else {
                gleam.max(0.7 * gleam / (gleam + dull)).clamp(0.02, 0.9)
            };
            let roll = rng.next();
            let (side, up) = basis(n);
            if roll < shiny {
                let a2 = m.rough.powi(4);
                let (x, a) = (rng.next(), rng.next() * TAU);
                let cos = ((1.0 - x) / (1.0 + (a2 - 1.0) * x)).max(0.0).sqrt();
                let sin = (1.0 - cos * cos).max(0.0).sqrt();
                let h = side * (sin * a.cos()) + up * (sin * a.sin()) + n * cos;
                d = (d - h * 2.0 * d.dot(h)).normalize();
                if d.dot(face) <= 0.0 {
                    break;
                }
                left *= fresnel / shiny;
                from = p + face * off;
            } else if let Some((i, met)) = &eye {
                left *= (Vec3::ONE - fresnel) / (1.0 - shiny);
                let within = self.eyes[*i].within(met, d, sun, self.outside(), rng);
                if let Some((at, add, out)) = within.lit {
                    sum += left * add * self.sunlight * self.sunny(at + out * off, sun);
                }
                let Some((at, way, keeps)) = within.on else {
                    break;
                };
                left *= keeps;
                (from, d) = (at + way * off, way);
            } else {
                let r = rng.disc();
                let up_ = (1.0 - r.length_squared()).max(0.0).sqrt();
                let w = side * r.x + up * r.y + n * up_;
                let (back, front) = (m.through.max_element(), m.colour.max_element());
                let share = back / (back + front).max(1e-4);
                left /= 1.0 - shiny;
                if rng.next() < share {
                    left *= m.through / share;
                    d = -w;
                    from = p - face * off;
                } else {
                    left *= m.colour * (Vec3::ONE - fresnel) / (1.0 - share);
                    d = w;
                    if d.dot(face) < 0.0 {
                        d -= face * 2.0 * d.dot(face);
                    }
                    from = p + face * off;
                }
            }
            if bounce > 1 {
                let stay = left.max_element().clamp(0.05, 1.0);
                if rng.next() > stay {
                    break;
                }
                left /= stay;
            }
        }
        sum
    }

    /// Light along a ray through clear things: each layer lets `through`
    /// pass straight on and glows with `colour`, more where it is seen aslant.
    /// Water takes `murk` of it for each length of the way past the focus.
    /// A face with a `film` bounds jelly: `film.x` is what each length of the
    /// way in it scatters, and such a face also mirrors, and bends what is
    /// seen behind it.
    fn clear(&self, from: Vec3, d: Vec3, focus: f32, murk: f32) -> Vec3 {
        let (mut sum, mut left, mut start) = (Vec3::ZERO, Vec3::ONE, 0.0);
        let (mut within, mut seen) = (None::<(f32, f32)>, d);
        for _ in 0..200 {
            let Some(h) = self.nearest(from, d, start, 1e6) else {
                break;
            };
            start = h.t * 1.000_002 + 1e-6;
            let (c, _) = self.corner(&h);
            let kind = self.tris[h.tri as usize].kind;
            let Some(m) = (self.matter)(kind, &c, true, 0.0) else {
                continue;
            };
            let far = (-(h.t - focus).max(0.0) * murk).exp();
            let across = c.n.dot(d);
            if m.film.x > 0.0 {
                if let Some((since, thick)) = within.take() {
                    let stop = (1.0 - (-(h.t - since) * thick).exp()) * far;
                    sum += left * stop * m.colour;
                    left *= 1.0 - stop;
                } else {
                    within = Some((h.t, m.film.x));
                }
                let n = if across > 0.0 { -c.n } else { c.n };
                let fresnel = 0.004 + 0.30 * (1.0 - across.abs()).powi(4);
                let back = d - n * 2.0 * d.dot(n);
                let glint = back.dot(self.sun).max(0.0).powf(m.film.y);
                sum += left * far * fresnel * (self.sky)(back);
                sum += left * far * (0.02 + fresnel) * glint * self.sunlight;
                seen = (seen - n * 0.05 * (1.0 - across.abs())).normalize();
            }
            let aslant = 1.0 / across.abs().max(0.07);
            let stop = (Vec3::ONE - m.through.powf(aslant)) * far;
            sum += left * stop * m.colour;
            left *= Vec3::ONE - stop;
            if left.max_element() < 0.01 {
                return sum;
            }
        }
        sum + left * (self.backdrop)(seen)
    }

    /// As `picture`, of things light goes straight through.
    pub fn glow(&self, lens: &Lens, size: (usize, usize), rays: usize, murk: f32) -> Vec<Vec3> {
        self.expose(lens, size, rays, &|eye, d, _, _| {
            self.clear(eye, d, lens.focus, murk)
        })
    }

    pub fn picture(&self, lens: &Lens, size: (usize, usize), rays: usize) -> Vec<Vec3> {
        if let Some(to) = std::env::var_os("DUMP") {
            self.dump(lens, &to);
            std::process::exit(0);
        }
        // From where a photograph was taken, as `tools/photo_lay.py` found it:
        // the eye, ahead, up, and the height of the picture.
        let asked = said("SHOT").first().map(|n| Lens {
            eye: vec3(n[0], n[1], n[2]),
            to: vec3(n[0] + n[3], n[1] + n[4], n[2] + n[5]),
            view: n[9],
            open: 0.0,
            focus: 1.0,
        });
        let lens = asked.as_ref().unwrap_or(lens);
        // Where on the animal these pixels are: `PROBE=X,Y;X,Y`.
        let (ahead, right, up) = lens.axes();
        for at in said("PROBE") {
            let (w, h) = (size.0 as f32, size.1 as f32);
            let (x, y) = ((at[0] - 0.5 * w) / h, (0.5 * h - at[1]) / h);
            let d = (ahead + (right * x + up * y) * lens.view).normalize();
            let hit = self.cast(lens.eye, d, 1e6, 0.0);
            println!("{at:?} {:?}", hit.map(|f| lens.eye + d * f.t));
        }
        if let Some((all, say)) = ASKED.get() {
            for [x, y] in all {
                let d = (ahead + (right * *x + up * *y) * lens.view).normalize();
                let hit = self.cast(lens.eye, d, 1e6, 0.0);
                println!("traced {}", hit.map_or("nothing".into(), |f| say(lens.eye + d * f.t)));
            }
        }
        let near = crate::eye::near(&self.eyes, lens);
        let lens = near.as_ref().unwrap_or(lens);
        self.expose(lens, size, rays, &|eye, d, fine, rng| {
            if self.passes != Vec3::ZERO {
                WHEN.set(rng.next() - 0.5);
            }
            self.trace(eye, d, fine, rng)
        })
    }

    /// Every triangle as thirteen numbers, its corners, colour and kind, for
    /// `tools/overlay.py`, which lays ours over a photograph.
    fn dump(&self, lens: &Lens, to: &std::ffi::OsStr) {
        let mut out = Vec::with_capacity(self.tris.len() * 52);
        let fine = lens.view * (lens.to - lens.eye).length() / 1000.0;
        for t in &self.tris {
            let mean = |f: &dyn Fn(&Corner) -> Vec3| (f(&t.c[0]) + f(&t.c[1]) + f(&t.c[2])) / 3.0;
            let uv = (t.c[0].uv + t.c[1].uv + t.c[2].uv) / 3.0;
            let mid = Corner {
                p: mean(&|c| c.p),
                n: mean(&|c| c.n).normalize_or_zero(),
                colour: mean(&|c| c.colour),
                uv,
            };
            let Some(m) = (self.matter)(t.kind, &mid, true, fine) else {
                continue;
            };
            for v in [t.c[0].p, t.c[1].p, t.c[2].p, m.colour] {
                for x in v.to_array() {
                    out.extend(x.to_le_bytes());
                }
            }
            out.extend(f32::from(t.kind).to_le_bytes());
        }
        std::fs::write(to, out).expect("the triangles");
    }

    fn expose(
        &self,
        lens: &Lens,
        (w, h): (usize, usize),
        rays: usize,
        see: &(dyn Fn(Vec3, Vec3, f32, &mut Rng) -> Vec3 + Sync),
    ) -> Vec<Vec3> {
        let from = From::asked();
        let turned;
        let (lens, [right, up, ahead]) = if let Some(f) = &from {
            turned = Lens {
                eye: f.to - f.ahead() * f.far,
                to: f.to,
                view: f.high / f.far,
                open: 0.0,
                focus: f.far,
            };
            (&turned, [f.right, f.up, f.ahead()])
        } else {
            let (ahead, right, up) = lens.axes();
            (lens, [right, up, ahead])
        };
        let row = std::sync::atomic::AtomicUsize::new(0);
        let threads = std::thread::available_parallelism().map_or(4, usize::from);
        let mut all = vec![Vec3::ZERO; w * h];
        let parts: Vec<Vec<(usize, Vec<Vec3>)>> = std::thread::scope(|s| {
            let work = || {
                let mut done = Vec::new();
                loop {
                    let y = row.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if y >= h {
                        return done;
                    }
                    let mut rng = Rng(y as u64 * 7_907_917 + 11);
                    let line = (0..w)
                        .map(|x| {
                            if let Some((_, was)) = self.only.as_ref().filter(|o| !o.0[y * w + x]) {
                                return was[y * w + x];
                            }
                            let mut sum = Vec3::ZERO;
                            for _ in 0..rays {
                                let px = (x as f32 + rng.next() - w as f32 * 0.5) / h as f32;
                                let py = (h as f32 * 0.5 - y as f32 - rng.next()) / h as f32;
                                let d = ahead + (right * px + up * py) * lens.view;
                                let at = lens.eye + d * lens.focus;
                                let o = rng.disc() * lens.open;
                                let eye = lens.eye + right * o.x + up * o.y;
                                let c = see(
                                    eye,
                                    (at - eye).normalize(),
                                    lens.view / h as f32,
                                    &mut rng,
                                );
                                sum += c.min(Vec3::splat(12.0));
                            }
                            sum / rays as f32
                        })
                        .collect();
                    done.push((y, line));
                }
            };
            let hands: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
            hands
                .into_iter()
                .map(|h| h.join().expect("a thread stopped"))
                .collect()
        });
        for (y, line) in parts.into_iter().flatten() {
            all[y * w..(y + 1) * w].copy_from_slice(&line);
        }
        all
    }
}

fn basis(n: Vec3) -> (Vec3, Vec3) {
    let a = n.any_orthonormal_vector();
    (a, n.cross(a))
}

fn split(nodes: &mut Vec<Node>, boxes: &[(Vec3, Vec3)], order: &mut [u32], base: u32) {
    let hull = |o: &[u32]| {
        o.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), &i| {
            let (l, h) = boxes[i as usize];
            (a.min(l), b.max(h))
        })
    };
    let (low, high) = hull(order);
    let me = nodes.len();
    nodes.push(Node {
        low,
        high,
        at: base,
        count: order.len() as u32,
    });
    if order.len() <= 4 {
        return;
    }
    // Cut where the boxes on both sides cost least.
    let mid = |i: u32| boxes[i as usize].0 + boxes[i as usize].1;
    let (a, b) = order.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), &i| {
        (a.min(mid(i)), b.max(mid(i)))
    });
    let area = |(l, h): (Vec3, Vec3)| {
        let e = (h - l).max(Vec3::ZERO);
        e.x * e.y + e.y * e.z + e.z * e.x
    };
    let mut best = (f32::MAX, 0, 0.0);
    for axis in 0..3 {
        if b[axis] - a[axis] < 1e-7 {
            continue;
        }
        const BINS: usize = 12;
        let mut bins = [(0u32, Vec3::MAX, Vec3::MIN); BINS];
        for &i in order.iter() {
            let k = ((mid(i)[axis] - a[axis]) / (b[axis] - a[axis]) * BINS as f32) as usize;
            let e = &mut bins[k.min(BINS - 1)];
            *e = (
                e.0 + 1,
                e.1.min(boxes[i as usize].0),
                e.2.max(boxes[i as usize].1),
            );
        }
        for cut in 1..BINS {
            let side = |r: &[(u32, Vec3, Vec3)]| {
                let s = r.iter().fold((0, Vec3::MAX, Vec3::MIN), |s, e| {
                    (s.0 + e.0, s.1.min(e.1), s.2.max(e.2))
                });
                if s.0 == 0 {
                    f32::MAX
                } else {
                    s.0 as f32 * area((s.1, s.2))
                }
            };
            let cost = side(&bins[..cut]) + side(&bins[cut..]);
            if cost < best.0 {
                best = (
                    cost,
                    axis,
                    a[axis] + (b[axis] - a[axis]) * cut as f32 / BINS as f32,
                );
            }
        }
    }
    let mut k = 0;
    if best.0 < f32::MAX {
        for i in 0..order.len() {
            if mid(order[i])[best.1] < best.2 {
                order.swap(i, k);
                k += 1;
            }
        }
    }
    if k == 0 || k == order.len() {
        k = order.len() / 2;
    }
    let (l, r) = order.split_at_mut(k);
    split(nodes, boxes, l, base);
    let right = nodes.len() as u32;
    split(nodes, boxes, r, base + k as u32);
    nodes[me].at = right;
    nodes[me].count = 0;
}

/// Into the range of a screen: soft shoulders, a little contrast.
pub fn develop(c: Vec3, light: f32) -> [u8; 3] {
    let c = c * light;
    let film = |x: f32| ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
    let c = vec3(film(c.x), film(c.y), film(c.z));
    c.to_array().map(|x| {
        let s = if x < 0.003_130_8 {
            x * 12.92
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0 + 0.5) as u8
    })
}

/// The lamps a photographer had, from `LAMPS`: for each the way to it, half
/// its width in degrees and how bright it is, with semicolons between.
pub fn lamps_said() -> Vec<(Vec3, f32, Vec3)> {
    let said = std::env::var("LAMPS").unwrap_or_default();
    let one = |s: &str| {
        let v: Vec<f32> = s.split(',').map(|v| v.parse().expect("a number")).collect();
        let wide = v[3].to_radians();
        let light = Vec3::new(0.92, 0.98, 1.10) * v[4];
        (Vec3::from_slice(&v).normalize(), (0.95 * wide).cos(), light)
    };
    said.split(';').filter(|s| !s.is_empty()).map(one).collect()
}

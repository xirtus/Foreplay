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

#[derive(Clone, Copy)]
#[repr(C)]
struct Node {
    low: Vec3,
    /// A leaf holds `count` triangles from `at`; a branch its right child.
    at: u32,
    high: Vec3,
    count: u32,
}

impl Node {
    fn wide(&self) -> (bevy_math::Vec3A, bevy_math::Vec3A) {
        (self.low.into(), self.high.into())
    }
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

thread_local! {
    /// Colour, facing and distance of what the last ray met first.
    /// When in the exposure this ray is, from -0.5 to 0.5.
    static WHEN: std::cell::Cell<f32> = const { std::cell::Cell::new(0.0) };
    static FIRST: std::cell::Cell<(Vec3, Vec3, f32)> = const { std::cell::Cell::new((Vec3::ZERO, Vec3::ZERO, 0.0)) };
}

/// The first thing on a ray.
struct Found {
    t: f32,
    m: Matter,
    p: Vec3,
    face: Vec3,
    /// Which eye, if it is one.
    eye: Option<(usize, Met)>,
    peel: bool,
}

/// What a layer lacks: all that lies in here was taken away.
#[derive(Clone, Copy, Debug)]
pub enum Gone {
    Nothing,
    All,
    /// Between two planes across `way`.
    Slab { way: Vec3, from: f32, to: f32 },
    Ball { at: Vec3, r: f32 },
    /// All but what lies between two planes.
    Beyond { way: Vec3, from: f32, to: f32 },
}

impl Gone {
    /// Where a ray enters it and leaves it.
    fn cross(&self, from: Vec3, d: Vec3) -> Option<(f32, f32)> {
        match *self {
            Gone::Nothing => None,
            Gone::All => Some((f32::NEG_INFINITY, f32::INFINITY)),
            Gone::Slab { way, from: a, to: b } | Gone::Beyond { way, from: a, to: b } => {
                let (p, v) = (way.dot(from), way.dot(d));
                if v.abs() < 1e-7 {
                    return (p > a && p < b).then_some((f32::NEG_INFINITY, f32::INFINITY));
                }
                let (x, y) = ((a - p) / v, (b - p) / v);
                Some((x.min(y), x.max(y)))
            }
            Gone::Ball { at, r } => {
                let v = from - at;
                let b = v.dot(d);
                let q = b * b - v.length_squared() + r * r;
                (q > 0.0).then(|| (-b - q.sqrt(), -b + q.sqrt()))
            }
        }
    }
    fn out(&self, p: Vec3, d: Vec3) -> Vec3 {
        match *self {
            Gone::Slab { way, .. } | Gone::Beyond { way, .. } => -way * way.dot(d).signum(),
            Gone::Ball { at, .. } => (at - p).normalize_or(-d),
            _ => -d,
        }
    }
}

/// One layer of a body, sorted by itself, of which a part can be taken away.
pub struct Peel {
    pub tris: Vec<Tri>,
    /// The same faces while the animal is at rest: what they are made of is
    /// asked there, so that nothing swims on it as it moves.
    rest: Vec<Tri>,
    nodes: Vec<Wide>,
    /// The corners alone, in the same order: all that most rays ask for.
    flat: Vec<[Vec3; 3]>,
    pub gone: Gone,
    /// Where alone it is seen, if not everywhere.
    pub only: Gone,
    /// What its cut face is made of, if it is solid.
    pub cut: Option<u16>,
    /// Each piece is made of the same all through, as a liver is.
    pub even: bool,
    /// It is one closed body, like flesh, whatever a single ray says.
    pub solid_all: bool,
}

impl Peel {
    pub fn new(tris: Vec<Tri>, rest: Vec<Tri>, cut: Option<u16>) -> Self {
        assert!(rest.is_empty() || rest.len() == tris.len(), "every face has its place at rest");
        let mut me = Self { tris, rest, nodes: Vec::new(), flat: Vec::new(), gone: Gone::Nothing, only: Gone::Nothing, cut, even: false, solid_all: false };
        me.sort();
        me
    }
    fn sort(&mut self) {
        if self.tris.is_empty() {
            return;
        }
        let (order, nodes) = sorted(&self.tris);
        self.nodes = widened(&nodes);
        self.tris = many(order.len(), |i| self.tris[order[i] as usize]);
        self.flat = many(self.tris.len(), |i| self.tris[i].c.map(|c| c.p));
        if !self.rest.is_empty() {
            self.rest = many(order.len(), |i| self.rest[order[i] as usize]);
        }
    }

    /// Whether no light goes through it: all but hair.
    fn solid(&self) -> bool {
        !self.rest.is_empty()
    }

    /// Where on this way it is seen: before the part that is gone, and behind
    /// it, or only what is left between; and within what.
    fn ways(&self, from: Vec3, d: Vec3) -> Option<([(f32, f32, bool); 2], (f32, f32))> {
        let none = (f32::INFINITY, f32::INFINITY, false);
        let ways = match (self.gone, self.gone.cross(from, d)) {
            (Gone::Beyond { .. }, None) => return None,
            (Gone::Beyond { .. }, Some((a, b))) => [(a.max(0.0), b, a > 0.0), none],
            (_, None) => [(0.0, f32::INFINITY, false), none],
            (_, Some((a, b))) => [(0.0, a, false), (b.max(0.0), f32::INFINITY, b > 0.0 && b.is_finite())],
        };
        let only = match (self.only, self.only.cross(from, d)) {
            (Gone::Nothing, _) => (0.0, f32::INFINITY),
            (_, None) => return None,
            (_, Some(o)) => o,
        };
        Some((ways, only))
    }

    /// Whether it stands in this way at all.
    fn blocks(&self, from: Vec3, d: Vec3) -> bool {
        !self.nodes.is_empty() && self.ways(from, d).is_some_and(|(ways, only)| ways.iter().any(|w| {
            let (start, end) = (w.0.max(only.0), w.1.min(only.1));
            start < end && nearest_of(&self.nodes, &self.flat, from, d, start, end, true).is_some()
        }))
    }

    /// The matter at a hit, or on the cut face at `cut` with this normal.
    fn made(&self, h: &Hit, c: Corner, kind: u16, front: bool, fine: f32, cut: Option<(Vec3, Vec3)>, ask: Ask) -> Option<Matter> {
        if self.rest.is_empty() {
            return ask(kind, &cut.map_or(c, |(p, n)| Corner { p, n, ..c }), front, fine);
        }
        let k = h.tri as usize;
        let (now, was) = (turned(&self.tris[k]), turned(&self.rest[k]));
        let back = was * now.transpose();
        let (r, _) = corner_of(&self.rest, h);
        let mut asked = Corner { p: r.p, n: r.n, ..c };
        if let Some((p, n)) = cut {
            asked.p = r.p + back * (p - c.p);
            asked.n = back * n;
        }
        let mut m = ask(kind, &asked, front, fine)?;
        m.n = (back.transpose() * m.n).normalize_or(c.n);
        Some(m)
    }
}

type Ask<'a> = &'a (dyn Fn(u16, &Corner, bool, f32) -> Option<Matter> + Sync);

/// How a face lies in space.
fn turned(t: &Tri) -> bevy_math::Mat3 {
    let a = (t.c[1].p - t.c[0].p).normalize_or(Vec3::X);
    let n = a.cross(t.c[2].p - t.c[0].p).normalize_or(a.any_orthonormal_vector());
    bevy_math::Mat3::from_cols(a, n, a.cross(n))
}

pub struct Scene<'a> {
    pub peels: Vec<Peel>,
    pub tris: Vec<Tri>,
    eyes: Vec<Sight>,
    /// What stands still, then each part that moves, and where its faces begin.
    trees: Vec<(Vec<Wide>, usize)>,
    flat: Vec<[Vec3; 3]>,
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
    /// How many triangles and nodes stay when the others are changed.
    still: Option<(usize, usize)>,
    /// Which pixels are drawn; the others keep what is given here.
    pub only: Option<(Vec<bool>, Vec<Vec3>)>,
    /// Places along the animal where a line of light lies on it, and how bright.
    pub lines: Vec<(f32, Vec3)>,
    /// Round edges that glow: middle, radius and light.
    pub rings: Vec<(Vec3, f32, Vec3)>,
    /// How far the land goes past the camera while its shutter is open: who goes along with
    /// the camera is sharp, and the ground under it is not.
    pub passes: Vec3,
    /// Eyes that are not there now.
    pub blind: bool,
    /// Which rays: other ones for the second half of a picture.
    turn: std::sync::atomic::AtomicU64,
    /// The number of the picture in its film: grain must not stand still.
    pub shot: u64,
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

/// How often light is followed on, from `BOUNCES`.
fn bounces() -> usize {
    static MANY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MANY.get_or_init(|| std::env::var("BOUNCES").map_or(7, |v| v.parse().expect("a number")))
}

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
        let mut nodes = Vec::with_capacity(n);
        split(&mut nodes, &boxes, &mut order, 0);
        self.trees = if n == 0 { Vec::new() } else { vec![(widened(&nodes), 0)] };
        self.tris = order.iter().map(|&i| self.tris[i as usize]).collect();
        self.flat = self.tris.iter().map(|t| t.c.map(|c| c.p)).collect();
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
            peels: Vec::new(),
            tris,
            eyes: Vec::new(),
            trees: Vec::new(),
            flat: Vec::new(),
            matter,
            sky,
            backdrop,
            sun: sun.normalize(),
            sunlight,
            sun_size,
            water: None,
            under: false,
            lamps: Vec::new(),
            still: None,
            passes: Vec3::ZERO,
            only: None,
            lines: Vec::new(), rings: Vec::new(),
            blind: false,
            turn: std::sync::atomic::AtomicU64::new(0),
            shot: 0,
        }
        .build()
    }

    /// Puts these in the place of those given the last time, beside all that it
    /// was made with, which is sorted only once: for the pictures of a film.
    #[allow(dead_code, reason = "not every picture moves")]
    pub fn change(&mut self, mut parts: Vec<Vec<Tri>>) {
        let (tris, trees) = *self.still.get_or_insert((self.tris.len(), self.trees.len()));
        self.tris.truncate(tris);
        self.flat.truncate(tris);
        self.trees.truncate(trees);
        self.eyes = parts.iter_mut().flat_map(|p| p.extract_if(.., |t| t.kind == SIGHT)).map(|t| Sight::new(&t)).collect();
        parts.retain(|p| !p.is_empty());
        let sorted: Vec<(Order, Vec<Wide>)> = std::thread::scope(|s| {
            let hands: Vec<_> = parts
                .iter()
                .map(|p| {
                    s.spawn(move || {
                        let (order, nodes) = sorted(p);
                        (order, widened(&nodes))
                    })
                })
                .collect();
            hands.into_iter().map(|h| h.join().expect("a thread stopped")).collect()
        });
        // Millions of faces: each is there only once, and no more room is taken than they need.
        let more: usize = parts.iter().map(Vec::len).sum();
        self.tris.reserve_exact(more);
        self.flat.reserve_exact(more);
        for ((order, tree), part) in sorted.into_iter().zip(parts) {
            self.trees.push((tree, self.tris.len()));
            self.tris.extend(order.iter().map(|&i| part[i as usize]));
            self.flat.extend(order.iter().map(|&i| part[i as usize].c.map(|c| c.p)));
        }
    }

    fn corner(&self, h: &Hit) -> (Corner, Vec3) {
        corner_of(&self.tris, h)
    }

    /// What is seen of the layers on this way.
    fn peeled(&self, from: Vec3, d: Vec3, mut far: f32, fine: f32, past: bool) -> Option<Found> {
        let mut best = None;
        for l in &self.peels {
            if l.nodes.is_empty() || past && l.solid() { continue; }
            let Some((ways, only)) = l.ways(from, d) else { continue };
            for (start, end, opened) in ways {
                let opened = opened || only.0 > start;
                let (mut start, end) = (start.max(only.0), end.min(only.1));
                let b = start;
                let mut fresh = opened;
                for _ in 0..64 {
                    let end = end.min(far);
                    if start >= end { break; }
                    // At a cut its far wall counts even where another layer hides it.
                    let Some(h) = nearest_of(&l.nodes, &l.flat, from, d, start, if fresh && l.solid_all { f32::INFINITY } else { end }, false) else { break };
                    let (c, face) = corner_of(&l.tris, &h);
                    let front = face.dot(d) < 0.0;
                    // Only what has a wall the other way too was cut through; a thin sheet was not.
                    let inside = || {
                        let leaves = |way: Vec3| nearest_of(&l.nodes, &l.flat, from + d * b, way, 1e-5, 4.0, false).is_some_and(|h| corner_of(&l.tris, &h).1.dot(way) > 0.0);
                        // Where big muscles fold one way can be wrong: most of five decide.
                        if l.solid_all { [-d, Vec3::Y, Vec3::X, Vec3::NEG_X, Vec3::NEG_Y].into_iter().filter(|w| leaves(*w)).count() > 2 } else { leaves(-d) }
                    };
                    if fresh && (!front || l.solid_all) && let Some(kind) = l.cut && inside() {
                        // The ray came out of the gap into the middle of it.
                        let kind = if l.even { l.tris[h.tri as usize].kind } else { kind };
                        let p = from + d * b;
                        let n = l.gone.out(p, d);
                        if let Some(m) = l.made(&h, c, kind, true, fine * b, Some((p, n)), self.matter) {
                            far = b;
                            best = Some(Found { t: b, m, p, face: n, eye: None, peel: true });
                            break;
                        }
                    }
                    fresh = false;
                    if h.t >= end { break; }
                    let kind = l.tris[h.tri as usize].kind;
                    if let Some(m) = l.made(&h, c, kind, front, fine * h.t, None, self.matter) {
                        far = h.t;
                        best = Some(Found { t: h.t, m, p: c.p, face: if front { face } else { -face }, eye: None, peel: true });
                        break;
                    }
                    start = h.t * 1.000_01 + 1e-5;
                }
            }
        }
        best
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
        self.cast_past(from, d, far, fine, false)
    }

    /// The same, or without the solid layers.
    fn cast_past(&self, from: Vec3, d: Vec3, far: f32, fine: f32, past: bool) -> Option<Found> {
        let mut eye: Option<(usize, Met)> = None;
        for (i, s) in self.eyes.iter().enumerate().filter(|_| !self.blind) {
            if let Some(m) = s.meet(from, d, eye.map_or(far, |e| e.1.t)) {
                eye = Some((i, m));
            }
        }
        let far = eye.map_or(far, |e| e.1.t);
        let peel = self.peeled(from, d, far, fine, past);
        let far = peel.as_ref().map_or(far, |f| f.t);
        let mut start = 0.0;
        for _ in 0..64 {
            let Some(h) = self.nearest(from, d, start, far) else {
                break;
            };
            let (c, face) = self.corner(&h);
            let front = face.dot(d) < 0.0;
            let kind = self.tris[h.tri as usize].kind;
            if let Some(m) = (self.matter)(kind, &c, front, fine * h.t) {
                return Some(Found {
                    t: h.t,
                    m,
                    p: c.p + self.passes * WHEN.get(),
                    face: if front { face } else { -face },
                    eye: None,
                    peel: false,
                });
            }
            start = h.t * 1.000_01 + 1e-5;
        }
        if peel.is_some() {
            return peel;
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
            peel: false,
        })
    }

    fn nearest(&self, from: Vec3, d: Vec3, start: f32, far: f32) -> Option<Hit> {
        let from = from - self.passes * WHEN.get();
        let mut best: Option<Hit> = None;
        for (tree, first) in &self.trees {
            if let Some(h) = nearest_of(tree, &self.flat[*first..], from, d, start, best.as_ref().map_or(far, |b| b.t), false) {
                best = Some(Hit { tri: h.tri + *first as u32, ..h });
            }
        }
        best
    }

    /// How much of the sun gets here, through thin things too.
    fn sunny(&self, from: Vec3, d: Vec3) -> f32 {
        // What is solid needs no asking what it is made of.
        if self.peels.iter().any(|l| l.solid() && l.blocks(from, d)) {
            return 0.0;
        }
        let (mut from, mut left) = (from, 1.0);
        for _ in 0..5 {
            let Some(met) = self.cast_past(from, d, 1e6, 0.0, true) else {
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
        for bounce in 0..bounces() {
            let found = self.cast(from, d, 1e6, if bounce == 0 { fine } else { 0.0 });
            if bounce == 0 {
                FIRST.set(match &found {
                    Some(f) => (if f.eye.is_some() { Vec3::splat(0.2) } else { f.m.colour + f.m.through }, f.m.n, f.t.min(60.0)),
                    None => (Vec3::ONE, Vec3::ZERO, 60.0),
                });
            }
            let Some(found) = found else {
                sum += left
                    * if bounce == 0 {
                        (self.backdrop)(d)
                    } else {
                        let lamps = self.lamps.iter().filter(|l| finds && l.0.dot(d) > l.1);
                        (self.sky)(d) + lamps.map(|l| l.2).sum::<Vec3>()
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
            if found.peel {
                for (at, r, light) in &self.rings {
                    if (0.0001..0.0010 + 0.35 * fine * found.t).contains(&(p.distance(*at) - r).abs()) && (p - *at).x > -0.55 * r {
                        sum += left * *light;
                    }
                }
                for (z, light) in &self.lines {
                    // On the surface beside the cut, not on the cut itself.
                    if (0.0001..0.0016 + 0.35 * fine * found.t).contains(&(p.z - z).abs()) {
                        sum += left * *light;
                    }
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

    /// A picture with the grain taken out: light is evened over places of the
    /// same matter, facing and distance, no further than its own noise asks.
    pub fn clean(&self, lens: &Lens, (w, h): (usize, usize), rays: usize) -> Vec<Vec3> {
        let near = crate::eye::near(&self.eyes, lens);
        let lens = near.as_ref().unwrap_or(lens);
        let half = (rays / 2).max(1);
        // Both halves of the light, and what is seen: colour, facing and distance.
        let (ahead, right, up) = lens.axes();
        type Pixel = ([Vec3; 2], (Vec3, Vec3, f32));
        let all: Vec<Pixel> = rows(w, h, |x, y, rng| {
            if x == 0 {
                *rng = Rng(y as u64 * 7_907_917 + 11 + self.shot * 0x2_0F3A_91E5);
            }
            if let Some((_, was)) = self.only.as_ref().filter(|o| !o.0[y * w + x]) {
                // Like nothing else in the picture, so nothing is evened with it.
                return ([was[y * w + x]; 2], (Vec3::ONE, Vec3::ZERO, -1.0));
            }
            let (mut light, mut seen) = ([Vec3::ZERO; 2], (Vec3::ZERO, Vec3::ZERO, 0.0));
            for k in 0..2 * half {
                let px = (x as f32 + rng.next() - w as f32 * 0.5) / h as f32;
                let py = (h as f32 * 0.5 - y as f32 - rng.next()) / h as f32;
                let d = ahead + (right * px + up * py) * lens.view;
                let at = lens.eye + d * lens.focus;
                let o = rng.disc() * lens.open;
                let eye = lens.eye + right * o.x + up * o.y;
                WHEN.set((k as f32 + rng.next()) / (2 * half) as f32 - 0.5);
                light[k % 2] += self.trace(eye, (at - eye).normalize(), lens.view / h as f32, rng).min(Vec3::splat(2.6));
                let (c, n, far) = FIRST.get();
                seen.0 += c;
                seen.1 += n;
                seen.2 += far;
            }
            let each = 1.0 / half as f32;
            (light.map(|l| l * each), (seen.0 * 0.5 * each, seen.1 * 0.5 * each, seen.2 * 0.5 * each))
        });
        let one: Vec<Vec3> = all.iter().map(|p| p.0[0]).collect();
        let two: Vec<Vec3> = all.iter().map(|p| p.0[1]).collect();
        let guide: Vec<(Vec3, Vec3, f32)> = all.into_iter().map(|p| p.1).collect();
        // One lucky ray must not leave a bright speck: no pixel outshines all but two round it.
        let calm = |of: Vec<Vec3>| -> Vec<Vec3> {
            let bright = |c: Vec3| c.dot(vec3(0.3, 0.6, 0.1));
            rows(w, h, |x, y, _| {
                let mut near = [0.0f32; 8];
                let mut n = 0;
                for j in y.saturating_sub(1)..(y + 2).min(h) {
                    for i in x.saturating_sub(1)..(x + 2).min(w) {
                        if (i, j) != (x, y) {
                            near[n] = bright(of[j * w + i]);
                            n += 1;
                        }
                    }
                }
                near.sort_by(|a, b| b.total_cmp(a));
                let c = of[y * w + x];
                c * (1.10 * near[2] / bright(c).max(1e-6)).min(1.0)
            })
        };
        let (one, two) = (calm(one), calm(two));
        if std::env::var_os("TIME").is_some() { println!("rays done {:?}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() % 1000000); }
        let bare = |c: Vec3, i: usize| c / (guide[i].0 + 0.03);
        let mut light: Vec<Vec3> = (0..w * h).map(|i| bare((one[i] + two[i]) * 0.5, i)).collect();
        // How noisy it is, from how far both halves are apart, evened a little.
        let grain: Vec<f32> = (0..w * h).map(|i| (bare(one[i], i) - bare(two[i], i)).length_squared() * 0.25).collect();
        let mut noise: Vec<f32> = rows(w, h, |x, y, _| {
            let (mut s, mut k) = (0.0, 0.0);
            for j in y.saturating_sub(3)..(y + 4).min(h) {
                for i in x.saturating_sub(3)..(x + 4).min(w) {
                    s += grain[j * w + i];
                    k += 1.0;
                }
            }
            s / k
        });
        for step in [1isize, 2, 4, 8] {
            let new: Vec<(Vec3, f32)> = rows(w, h, |x, y, _| {
                let i = y * w + x;
                let (g, l) = (&guide[i], light[i]);
                let (mut sum, mut all, mut left) = (l * 0.140_625, 0.140_625f32, noise[i] * 0.140_625 * 0.140_625);
                let even = 1.0 / (5.0 * noise[i] + 1e-5);
                for dy in -2isize..=2 {
                    for dx in -2isize..=2 {
                        let (u, v) = (x as isize + dx * step, y as isize + dy * step);
                        if (dx == 0 && dy == 0) || u < 0 || v < 0 || u >= w as isize || v >= h as isize {
                            continue;
                        }
                        let j = v as usize * w + u as usize;
                        let o = &guide[j];
                        let c = (g.0 - o.0).length_squared() / (0.004 + 0.02 * g.0.length_squared());
                        let n = (g.1 - o.1).length_squared() / 0.05;
                        let f = ((g.2 - o.2) / (0.012 * g.2 * step as f32).max(1e-4)).powi(2);
                        let e = (l - light[j]).length_squared() * even;
                        let k = [0.375f32, 0.25, 0.0625][dx.unsigned_abs()] * [0.375f32, 0.25, 0.0625][dy.unsigned_abs()] * (-(c + n + f + e)).exp();
                        sum += light[j] * k;
                        left += noise[j] * k * k;
                        all += k;
                    }
                }
                (sum / all, left / (all * all))
            });
            for (i, (l, n)) in new.into_iter().enumerate() {
                light[i] = l;
                noise[i] = n;
            }
        }
        if std::env::var_os("TIME").is_some() { println!("evened {:?}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() % 1000000); }
        let kept = |i: usize| self.only.as_ref().filter(|o| !o.0[i]).map(|o| o.1[i]);
        (0..w * h).map(|i| kept(i).unwrap_or_else(|| light[i] * (guide[i].0 + 0.03))).collect()
    }

    /// The picture that comes `i`th in a film.
    pub fn frame(&mut self, i: usize, lens: &Lens, size: (usize, usize), rays: usize) -> Vec<Vec3> {
        self.shot = i as u64;
        // Under an even sky there is little grain, and what is small stays sharp.
        if std::env::var_os("RAW").is_some() { self.picture(lens, size, rays) } else { self.clean(lens, size, rays) }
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
        let near = crate::eye::near(&self.eyes, lens);
        let lens = near.as_ref().unwrap_or(lens);
        self.expose(lens, size, rays, &|eye, d, fine, rng| {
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
                    let mut rng = Rng(y as u64 * 7_907_917 + 11 + self.turn.load(std::sync::atomic::Ordering::Relaxed) * 0x51_7CC1_B727 + self.shot * 0x2_0F3A_91E5);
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
                                sum += c.min(Vec3::splat(2.6));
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

/// This for every number below `n`, worked out on all hands.
pub fn many<T: Send>(n: usize, one: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(4, usize::from);
    if n < 4096 {
        return (0..n).map(one).collect();
    }
    let part = n.div_ceil(threads);
    let parts: Vec<Vec<T>> = std::thread::scope(|s| {
        let one = &one;
        let hands: Vec<_> = (0..threads).map(|h| s.spawn(move || (h * part..((h + 1) * part).min(n)).map(one).collect())).collect();
        hands.into_iter().map(|h| h.join().expect("a thread stopped")).collect()
    });
    let mut all = Vec::with_capacity(n);
    parts.into_iter().for_each(|p| all.extend(p));
    all
}

type Order = std::sync::Arc<Vec<u32>>;

/// Set where what moves is torn and never the same twice: then nothing is worth keeping.
pub static ANEW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The order of these faces and the boxes round them. From picture to picture
/// a body only bends: the order it had serves again as long as its boxes have
/// not grown much, and only the boxes are measured anew.
fn sorted(tris: &[Tri]) -> (Order, Vec<Node>) {
    use std::hash::{Hash, Hasher};
    type Kept = std::collections::HashMap<(usize, u64), (Order, Vec<Node>, f64)>;
    static KEPT: std::sync::Mutex<Option<Kept>> = std::sync::Mutex::new(None);
    let mut sign = std::hash::DefaultHasher::new();
    for t in tris.iter().step_by(tris.len() / 97 + 1) {
        (t.kind, t.c.map(|c| c.uv.to_array().map(f32::to_bits))).hash(&mut sign);
    }
    let key = (tris.len(), sign.finish());
    let boxes: Vec<(Vec3, Vec3)> = many(tris.len(), |i| tris[i].c.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), c| (a.min(c.p), b.max(c.p))));
    let cost = |nodes: &[Node]| -> f64 {
        nodes.iter().map(|n| { let e = n.high - n.low; f64::from(e.x * e.y + e.y * e.z + e.z * e.x) }).sum()
    };
    let old = KEPT.lock().expect("no thread stopped").get_or_insert_default().get(&key).cloned();
    if let Some((order, mut nodes, was)) = old {
        for k in (0..nodes.len()).rev() {
            let n = nodes[k];
            let (low, high) = if n.count == 0 {
                let (l, r) = (nodes[k + 1], nodes[n.at as usize]);
                (l.low.min(r.low), l.high.max(r.high))
            } else {
                order[n.at as usize..(n.at + n.count) as usize].iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), &i| (a.min(boxes[i as usize].0), b.max(boxes[i as usize].1)))
            };
            (nodes[k].low, nodes[k].high) = (low, high);
        }
        if std::env::var_os("TIME").is_some() { println!("{} faces, {:.2} of the cost", tris.len(), cost(&nodes) / was); }
        if cost(&nodes) < 1.15 * was {
            return (order, nodes);
        }
    }
    let mut order: Vec<u32> = (0..tris.len() as u32).collect();
    let mut nodes = Vec::with_capacity(tris.len());
    split(&mut nodes, &boxes, &mut order, 0);
    let order = Order::new(order);
    if ANEW.load(std::sync::atomic::Ordering::Relaxed) {
        return (order, nodes);
    }
    let c = cost(&nodes);
    let mut kept = KEPT.lock().expect("no thread stopped");
    let kept = kept.get_or_insert_default();
    // What a film no longer shows need not be kept.
    if kept.len() > 120 {
        kept.clear();
    }
    kept.insert(key, (order.clone(), nodes.clone(), c));
    (order, nodes)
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
    let right;
    if l.len().min(r.len()) > 100_000 {
        // Both halves at once.
        let [mut a, mut b] = [Vec::with_capacity(l.len()), Vec::with_capacity(r.len())];
        std::thread::scope(|s| {
            s.spawn(|| split(&mut a, boxes, l, base));
            split(&mut b, boxes, r, base + k as u32);
        });
        right = (nodes.len() + a.len()) as u32;
        for part in [a, b] {
            let by = nodes.len() as u32;
            nodes.extend(part.into_iter().map(|n| if n.count == 0 { Node { at: n.at + by, ..n } } else { n }));
        }
    } else {
        split(nodes, boxes, l, base);
        right = nodes.len() as u32;
        split(nodes, boxes, r, base + k as u32);
    }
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

/// Eight boxes side by side, which are asked all at once.
#[derive(Clone)]
#[repr(C, align(64))]
struct Wide {
    low: [[f32; 8]; 3],
    high: [[f32; 8]; 3],
    /// Where its faces begin, or which eight boxes lie in it.
    at: [u32; 8],
    /// How many faces; 0 for a box of boxes.
    count: [u32; 8],
}

/// A tree of two branches each made one of eight.
fn widened(nodes: &[Node]) -> Vec<Wide> {
    if nodes.is_empty() {
        return Vec::new();
    }
    let area = |n: &Node| {
        let e = n.high - n.low;
        e.x * e.y + e.y * e.z + e.z * e.x
    };
    let empty = || Wide { low: [[f32::INFINITY; 8]; 3], high: [[f32::NEG_INFINITY; 8]; 3], at: [0; 8], count: [0; 8] };
    let mut all = Vec::with_capacity(nodes.len() / 8 + 1);
    all.push(empty());
    let mut todo = vec![(0u32, 0u32)];
    while let Some((from, to)) = todo.pop() {
        let mut kids = [from; 8];
        let mut n = 1;
        while n < 8 {
            // The biggest box that can be opened is.
            let Some(k) = (0..n).filter(|&k| nodes[kids[k] as usize].count == 0).max_by(|&a, &b| area(&nodes[kids[a] as usize]).total_cmp(&area(&nodes[kids[b] as usize]))) else { break };
            kids[n] = nodes[kids[k] as usize].at;
            kids[k] += 1;
            n += 1;
        }
        for (k, &kid) in kids.iter().enumerate().take(n) {
            let node = &nodes[kid as usize];
            for a in 0..3 {
                all[to as usize].low[a][k] = node.low[a];
                all[to as usize].high[a][k] = node.high[a];
            }
            all[to as usize].count[k] = node.count;
            all[to as usize].at[k] = if node.count == 0 {
                todo.push((kid, all.len() as u32));
                all.push(empty());
                all.len() as u32 - 1
            } else {
                node.at
            };
        }
    }
    all
}

fn nearest_of(nodes: &[Wide], flat: &[[Vec3; 3]], from: Vec3, d: Vec3, start: f32, far: f32, any: bool) -> Option<Hit> {
    if nodes.is_empty() {
        return None;
    }
    let inv = d.recip();
    let mut best = Hit { t: far, tri: u32::MAX, u: 0.0, v: 0.0 };
    // A box of boxes, or some faces, and how far off it is.
    let mut stack = [(0u32, 0u32, 0.0f32); 256];
    let mut top = 1;
    while top > 0 {
        top -= 1;
        let (at, count, near) = stack[top];
        if near > best.t {
            continue;
        }
        if count == 0 {
            let node = &nodes[at as usize];
            let (mut a, mut b) = ([start; 8], [best.t; 8]);
            for x in 0..3 {
                // The side that the ray meets first is known from its way.
                let (first, last) = if inv[x] >= 0.0 { (&node.low[x], &node.high[x]) } else { (&node.high[x], &node.low[x]) };
                let (o, i) = (from[x], inv[x]);
                for k in 0..8 {
                    a[k] = a[k].max((first[k] - o) * i);
                    b[k] = b[k].min((last[k] - o) * i);
                }
            }
            let mut met = 0u32;
            for k in 0..8 {
                met |= u32::from(a[k] <= b[k]) << k;
            }
            // Onto the pile, the nearest on top.
            let floor = top;
            while met != 0 {
                let k = met.trailing_zeros() as usize;
                met &= met - 1;
                let mut j = top;
                while j > floor && stack[j - 1].2 < a[k] {
                    stack[j] = stack[j - 1];
                    j -= 1;
                }
                stack[j] = (node.at[k], node.count[k], a[k]);
                top += 1;
            }
            continue;
        }
        for k in at..at + count {
            let c = &flat[k as usize];
            let (e, g) = (c[1] - c[0], c[2] - c[0]);
            let p = d.cross(g);
            let det = e.dot(p);
            if det.abs() < 1e-12 {
                continue;
            }
            let s = (from - c[0]) / det;
            let u = s.dot(p);
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let q = s.cross(e);
            let v = d.dot(q);
            let t = g.dot(q);
            if v >= 0.0 && u + v <= 1.0 && t > start && t < best.t {
                best = Hit { t, tri: k, u, v };
                if any {
                    return Some(best);
                }
            }
        }
    }
    (best.tri != u32::MAX).then_some(best)
}

fn corner_of(tris: &[Tri], h: &Hit) -> (Corner, Vec3) {
    let t = &tris[h.tri as usize].c;
    let w = 1.0 - h.u - h.v;
    let mix = |f: fn(&Corner) -> Vec3| f(&t[0]) * w + f(&t[1]) * h.u + f(&t[2]) * h.v;
    let c = Corner { p: mix(|c| c.p), n: mix(|c| c.n).normalize_or(Vec3::Y), colour: mix(|c| c.colour), uv: t[0].uv * w + t[1].uv * h.u + t[2].uv * h.v };
    (c, (t[1].p - t[0].p).cross(t[2].p - t[0].p).normalize_or(c.n))
}

/// Something for every pixel, worked out row by row on all hands.
fn rows<T: Send + Clone>(w: usize, h: usize, one: impl Fn(usize, usize, &mut Rng) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(4, usize::from);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(usize, Vec<T>)> = std::thread::scope(|s| {
        let hands: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let y = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if y >= h {
                            return done;
                        }
                        let mut rng = Rng(y as u64 * 977 + 5);
                        done.push((y, (0..w).map(|x| one(x, y, &mut rng)).collect()));
                    }
                })
            })
            .collect();
        hands.into_iter().flat_map(|h| h.join().expect("a thread stopped")).collect()
    });
    all.sort_by_key(|r| r.0);
    all.into_iter().flat_map(|r| r.1).collect()
}

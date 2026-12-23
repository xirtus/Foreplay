// SPDX-License-Identifier: MPL-2.0
//! A model made light enough to draw in a game.
//!
//! The pictures of this crate come from pieces with hundreds of thousands of corners and finishes
//! worked out at every point. Here the same model is brought to a few steps of detail, its finishes
//! are painted into textures, and the light of its lamps and what it sees of the sky are worked
//! out once for every corner. The result knows nothing of any renderer.

use crate::look::{self, Finish, Kind, Surface, shade};
use crate::thin::{split, thinned};
use crate::model::{Mesh, Model, Shape, chance, corner_normals};
use bevy_math::{Affine3A, Vec2, Vec3};
use std::collections::HashMap;

/// A corner.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dot {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Multiplies the page; the last is what one cannot see through.
    pub color: [f32; 4],
    pub metal: f32,
    pub rough: f32,
    /// Share of the open sky that reaches it.
    pub sky: f32,
    /// Light of the model's own lamps, or its own glow above 1.
    pub lamp: f32,
    /// Varnished, glazed or enamelled.
    pub coat: f32,
}
/// Bytes of a corner in a file.
const PACKED: usize = 22;

/// Least of place and page place, and how far they reach.
fn span(dots: &[Dot]) -> ([f32; 5], [f32; 5]) {
    let (mut lo, mut hi) = ([f32::MAX; 5], [f32::MIN; 5]);
    for d in dots {
        for (i, x) in d.pos.iter().chain(&d.uv).enumerate() {
            lo[i] = lo[i].min(*x);
            hi[i] = hi[i].max(*x);
        }
    }
    let size = [0, 1, 2, 3, 4].map(|i| (hi[i] - lo[i]).max(1e-6));
    (lo, size)
}

/// Changes with the code that decides how a model looks, for the names of files kept.
#[must_use]
pub fn cook_id() -> u64 {
    let all: [&[u8]; 13] = [include_bytes!("lite.rs"), include_bytes!("thin.rs"), include_bytes!("look.rs"), include_bytes!("model.rs"), include_bytes!("carriage.rs"), include_bytes!("rooms.rs"), include_bytes!("furniture.rs"), include_bytes!("engine.rs"), include_bytes!("cab.rs"), include_bytes!("tender.rs"), include_bytes!("bogie.rs"), include_bytes!("letters.rs"), include_bytes!("track.rs")];
    all.iter().flat_map(|b| b.iter()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
}

/// Corners and triangles on one bone that share a page.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Piece {
    pub bone: u16,
    pub page: u16,
    /// Glass, lace: drawn after everything solid.
    pub clear: bool,
    pub dots: Vec<Dot>,
    pub tris: Vec<u32>,
}

/// A texture: colour (sRGB, with opacity), bend of the surface, and shine (green rough, blue metal,
/// red how much of it is standing fibres, alpha 1 where those are wool and 0 where they are silk).
#[derive(Clone, Debug, PartialEq)]
pub struct Page {
    pub wide: u32,
    pub high: u32,
    pub color: Vec<u8>,
    pub bend: Vec<u8>,
    pub shine: Vec<u8>,
}

/// A step of detail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    /// How far a surface may move, metres.
    pub fine: f32,
    /// Corners at least this often, so that light shows on flat walls.
    pub long: f32,
    /// Pieces smaller than this go altogether.
    pub least: f32,
    /// Finishes from the pages; without them every corner keeps one colour.
    pub painted: bool,
}

/// From inside or beside it, from across the line, from a hillside, from the horizon.
pub const STEPS: [Step; 4] = [
    Step { fine: 0.0012, long: 0.45, least: 0.0, painted: true },
    Step { fine: 0.003, long: 0.7, least: 0.009, painted: true },
    Step { fine: 0.012, long: 2.0, least: 0.04, painted: false },
    Step { fine: 0.05, long: 6.0, least: 0.18, painted: false },
];

#[derive(Clone, Debug, PartialEq)]
pub struct Lite {
    /// Page 0 is plain white.
    pub pages: Vec<Page>,
    /// One list for each of the steps asked for.
    pub steps: Vec<Vec<Piece>>,
}

/// How a finish gets onto a page.
#[derive(Clone, Copy, PartialEq)]
enum Sort {
    /// Colour at the corners is enough.
    Plain,
    /// A cloth or veneer that repeats: size of the repeat in metres, texels along and across, and
    /// whether the design keeps its place in the middle of the piece.
    Repeats([f32; 2], [u32; 2], bool),
    /// A design made for the size of the piece, at metres for each texel.
    Whole(f32),
}

fn sort(s: &Shape) -> Sort {
    let wide = s.half.max_element();
    match s.finish.kind {
        // small or thin things show no grain
        Kind::Wood | Kind::Sleeper | Kind::Boards if wide > 0.06 => Sort::Repeats([1.28, 0.32], [512, 256], false),
        Kind::Burr if wide > 0.06 => Sort::Repeats([0.64, 0.64], [384, 384], false),
        Kind::Velvet if wide > 0.06 => Sort::Repeats([0.50, 0.50], [256, 256], false),
        Kind::Leather if wide > 0.06 => Sort::Repeats([0.40, 0.40], [256, 256], false),
        Kind::Grimy | Kind::Canvas | Kind::Coal if wide > 0.12 => Sort::Repeats([1.0, 1.0], [256, 256], false),
        Kind::Genoa => Sort::Repeats([0.17, 0.272], [160, 256], true),
        Kind::Damask => Sort::Repeats([0.21, 0.336], [160, 256], true),
        Kind::GiltLeather => Sort::Repeats([0.26, 0.416], [160, 256], true),
        Kind::Linen if wide > 0.06 => Sort::Repeats([0.13, 0.208], [128, 208], true),
        Kind::Lace => Sort::Repeats([0.13, 0.208], [160, 256], true),
        Kind::Etched if wide > 0.06 => Sort::Repeats([0.16, 0.256], [160, 256], true),
        Kind::Masonry => Sort::Repeats([4.0, 3.6], [512, 460], false),
        Kind::Marquetry => Sort::Whole(0.0020),
        Kind::Carpet | Kind::Persian(_) => Sort::Whole(0.0036),
        Kind::Turkey(_) if wide > 0.06 => Sort::Repeats([look::TURKEY; 2], [360, 360], true),
        Kind::Fresco => Sort::Whole(0.0045),
        Kind::Mural(_) => Sort::Whole(0.0032),
        Kind::Paper if wide > 0.06 && s.half.min_element() < 0.02 => Sort::Whole(0.0020),
        Kind::China if s.half.x > s.half.y * 3.0 => Sort::Whole(0.0025),
        _ => Sort::Plain,
    }
}

fn srgb(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    ((if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }) * 255.0 + 0.5) as u8
}

/// What one cannot see through, as a renderer without refraction wants it.
fn opacity(k: Kind, s: &Surface) -> f32 {
    match k {
        Kind::Glass => 0.10,
        Kind::Crystal => 0.14,
        Kind::Etched => if s.clear > 0.9 { 0.14 } else { 0.62 },
        Kind::Wine => 0.80,
        Kind::Lace => (1.0 - s.clear * 1.25).clamp(0.0, 1.0),
        _ => 1.0,
    }
}

fn clear(k: Kind) -> bool {
    matches!(k, Kind::Glass | Kind::Crystal | Kind::Etched | Kind::Wine | Kind::Lace)
}

/// Texels before they become bytes.
struct Paint {
    wide: usize,
    high: usize,
    base: Vec<Vec3>,
    alpha: Vec<f32>,
    /// Slope of the surface along the page.
    bend: Vec<Vec2>,
    rough: Vec<f32>,
    metal: Vec<f32>,
    /// Standing fibres: how much of it, and whether they are long wool or short silk.
    pile: Vec<Vec2>,
}

impl Paint {
    /// Paints `shape` from above its wide side.
    fn of(shape: &Shape, seed: u32, wide: usize, high: usize, at: impl Fn(f32, f32) -> Vec2, px: f32) -> Self {
        let mut p = Self { wide, high, base: vec![], alpha: vec![], bend: vec![], rough: vec![], metal: vec![], pile: vec![] };
        let h = shape.half;
        // the same choice of axes as `look::flat`
        let thin = if h.y <= h.x.min(h.z) { 1 } else if h.x < h.z { 0 } else { 2 };
        let probe = if look::vaulted(shape) { Vec2::new(1.0, 3.0) } else { look::flat(shape, Vec3::new(1.0, 2.0, 3.0)) };
        let axis = |v: f32| v as usize - 1;
        let (u, w) = (axis(probe.x), axis(probe.y));
        let _ = thin;
        let t = 3 - u - w;
        for j in 0..high {
            for i in 0..wide {
                let q = at((i as f32 + 0.5) / wide as f32, (j as f32 + 0.5) / high as f32);
                let (mut pos, mut n) = (Vec3::ZERO, Vec3::ZERO);
                pos[u] = q.x;
                pos[w] = q.y;
                pos[t] = h[t];
                if look::vaulted(shape) {
                    pos = Vec3::new(q.x / 1.5, -q.x / 1.5, q.y);
                }
                n[t] = 1.0;
                let s = shade(shape, seed, pos, n, px);
                p.base.push(s.base);
                p.alpha.push(opacity(shape.finish.kind, &s));
                p.bend.push(Vec2::new(s.normal[u], s.normal[w]) / s.normal[t].max(0.2));
                p.rough.push(gloss(&s));
                p.metal.push(s.metal);
                p.pile.push(if s.fibre == look::SILK { Vec2::ZERO } else { Vec2::new(s.pile, f32::from(u8::from(s.fibre == look::WOOL))) });
            }
        }
        p
    }

    /// Lets the last fifth run into what would have come before the first texel, so that the page
    /// repeats without a line.
    fn closed(self, wide: usize, high: usize) -> Self {
        let mut out = Self { wide, high, base: vec![], alpha: vec![], bend: vec![], rough: vec![], metal: vec![], pile: vec![] };
        let (mx, my) = (self.wide - wide, self.high - high);
        for j in 0..high {
            for i in 0..wide {
                // weight of the texel one repeat further on
                let a = if i < mx { 1.0 - (i as f32 + 0.5) / mx as f32 } else { 0.0 };
                let b = if j < my { 1.0 - (j as f32 + 0.5) / my as f32 } else { 0.0 };
                let k = |x: usize, y: usize| (j + if y == 1 { high } else { 0 }) * self.wide + i + if x == 1 { wide } else { 0 };
                let mut sum = (Vec3::ZERO, 0.0, Vec2::ZERO, 0.0, 0.0, Vec2::ZERO);
                for (x, y, g) in [(0, 0, (1.0 - a) * (1.0 - b)), (1, 0, a * (1.0 - b)), (0, 1, (1.0 - a) * b), (1, 1, a * b)] {
                    if g > 0.0 {
                        let k = k(x, y);
                        sum = (sum.0 + self.base[k] * g, sum.1 + self.alpha[k] * g, sum.2 + self.bend[k] * g, sum.3 + self.rough[k] * g, sum.4 + self.metal[k] * g, sum.5 + self.pile[k] * g);
                    }
                }
                out.base.push(sum.0);
                out.alpha.push(sum.1);
                out.bend.push(sum.2);
                out.rough.push(sum.3);
                out.metal.push(sum.4);
                out.pile.push(sum.5);
            }
        }
        out
    }

    fn page(&self) -> Page {
        let mut p = Page { wide: self.wide as u32, high: self.high as u32, color: vec![], bend: vec![], shine: vec![] };
        for i in 0..self.base.len() {
            let c = self.base[i];
            p.color.extend([srgb(c.x), srgb(c.y), srgb(c.z), (self.alpha[i].clamp(0.0, 1.0) * 255.0) as u8]);
            p.bend.extend(coded(self.bend[i]));
            p.shine.extend([self.pile[i].x, self.rough[i], self.metal[i], self.pile[i].y].map(|x| (x.clamp(0.0, 1.0) * 255.0) as u8));
        }
        p
    }
}

/// Green points up the page, as in glTF, and pages here run down.
fn coded(b: Vec2) -> [u8; 4] {
    let n = Vec3::new(b.x, -b.y, 1.0).normalize();
    let c = |x: f32| ((x * 0.5 + 0.5) * 255.0 + 0.5) as u8;
    [c(n.x), c(n.y), c(n.z), 255]
}

/// Roughness of what one sees first: the varnish lies over the wood.
fn gloss(s: &Surface) -> f32 {
    s.rough + (s.rough.min(0.30) - s.rough) * s.coat * 0.6
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(16)
}

/// Runs `f` over chunks of `items` on every core, in place.
fn spread<T: Send>(items: &mut [T], f: impl Fn(&mut T) + Sync) {
    let n = items.len().div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for c in items.chunks_mut(n) {
            let f = &f;
            s.spawn(move || c.iter_mut().for_each(f));
        }
    });
}

/// What fills the space of the body, for finding out what light reaches where.
struct Air {
    lo: Vec3,
    n: [usize; 3],
    full: Vec<u64>,
}
const VOXEL: f32 = 0.045;

impl Air {
    fn of(model: &Model, rest: &[Affine3A]) -> Self {
        let (lo, hi) = model.bounds("");
        let lo = lo - VOXEL * 2.0;
        let n = ((hi + VOXEL * 2.0 - lo) / VOXEL).ceil().as_uvec3().to_array().map(|x| x as usize);
        let mut a = Self { lo, n, full: vec![0; (n[0] * n[1] * n[2]).div_ceil(64)] };
        for p in &model.placed {
            let s = &model.shapes[p.shape as usize];
            if clear(s.finish.kind) || s.finish.kind == Kind::Glow || s.half.max_element() < 0.05 {
                continue;
            }
            let at = rest.get(p.bone as usize).copied().unwrap_or(Affine3A::IDENTITY) * p.at;
            let q: Vec<Vec3> = s.mesh.points.iter().map(|p| at.transform_point3(*p)).collect();
            for t in &s.mesh.tris {
                let t = t.map(|i| q[i as usize]);
                let long = t[0].distance(t[1]).max(t[0].distance(t[2])).max(t[1].distance(t[2]));
                let k = (long / (VOXEL * 0.75)).ceil().max(1.0) as usize;
                for i in 0..=k {
                    for j in 0..=k - i {
                        let (u, w) = (i as f32 / k as f32, j as f32 / k as f32);
                        if let Some(c) = a.cell(t[0] + (t[1] - t[0]) * u + (t[2] - t[0]) * w) {
                            a.full[c / 64] |= 1 << (c % 64);
                        }
                    }
                }
            }
        }
        a
    }

    fn cell(&self, p: Vec3) -> Option<usize> {
        let q = (p - self.lo) / VOXEL;
        if q.min_element() < 0.0 {
            return None;
        }
        let q = [q.x as usize, q.y as usize, q.z as usize];
        (q[0] < self.n[0] && q[1] < self.n[1] && q[2] < self.n[2]).then(|| (q[2] * self.n[1] + q[1]) * self.n[0] + q[0])
    }

    /// Whether nothing stands between `p` and `p + d`.
    fn open(&self, p: Vec3, d: Vec3) -> bool {
        let k = (d.length() / (VOXEL * 0.8)).ceil().max(1.0) as usize;
        for i in 0..k {
            match self.cell(p + d * (i as f32 / k as f32)) {
                Some(c) => if self.full[c / 64] >> (c % 64) & 1 == 1 { return false; },
                None => return true,
            }
        }
        true
    }
}

struct Lamp {
    at: Vec3,
    power: f32,
}

/// Lamps as points: glowing pieces close together count as one.
fn lamps(model: &Model, rest: &[Affine3A]) -> Vec<Lamp> {
    let mut out: Vec<(Vec3, f32)> = vec![];
    for p in &model.placed {
        let s = &model.shapes[p.shape as usize];
        if s.finish.kind != Kind::Glow {
            continue;
        }
        let at = rest.get(p.bone as usize).copied().unwrap_or(Affine3A::IDENTITY) * p.at;
        let c = Vec3::from(at.translation);
        let e = Vec3::from(s.finish.tint).element_sum() / 3.0 * (s.half.x * s.half.y + s.half.y * s.half.z + s.half.z * s.half.x);
        match out.iter_mut().find(|q| (q.0 / q.1).distance(c) < 0.45) {
            Some(q) => { q.0 += c * e; q.1 += e; }
            None => out.push((c * e, e)),
        }
    }
    out.into_iter().filter(|q| q.1 > 0.0).map(|(c, e)| Lamp { at: c / e, power: e }).collect()
}

impl Lite {
    /// Makes `model` light. `rest` gives the place of each bone while light is worked out.
    #[must_use]
    pub fn new(model: &Model, rest: &[Affine3A], steps: &[Step]) -> Self {
        let rest: Vec<Affine3A> = (0..model.bones.len()).map(|b| rest.get(b).copied().unwrap_or(Affine3A::IDENTITY)).collect();
        let book = Book::new(model);
        let air = Air::of(model, &rest);
        let lamps = lamps(model, &rest);
        let steps = steps.iter().map(|s| step(model, &rest, &book, &air, &lamps, s)).collect();
        Self { pages: book.pages, steps }
    }

    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o: Vec<u8> = vec![];
        let put = |o: &mut Vec<u8>, n: usize| o.extend((n as u32).to_le_bytes());
        put(&mut o, self.pages.len());
        for p in &self.pages {
            put(&mut o, p.wide as usize);
            put(&mut o, p.high as usize);
            for b in [&p.color, &p.bend, &p.shine] {
                o.extend(b);
            }
        }
        put(&mut o, self.steps.len());
        for s in &self.steps {
            put(&mut o, s.len());
            for p in s {
                for n in [p.bone as usize, p.page as usize, usize::from(p.clear), p.dots.len(), p.tris.len()] {
                    put(&mut o, n);
                }
                let (lo, size) = span(&p.dots);
                lo.iter().chain(&size).for_each(|x| o.extend(x.to_le_bytes()));
                for d in &p.dots {
                    for (i, x) in d.pos.iter().chain(&d.uv).enumerate() {
                        o.extend(((((x - lo[i]) / size[i]).clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).to_le_bytes());
                    }
                    o.extend(d.normal.map(|x| ((x * 0.5 + 0.5) * 255.0 + 0.5) as u8));
                    // roots keep the darks apart
                    o.extend(d.color.map(|x| (x.clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u8));
                    let lamp = if d.lamp >= 1.0 { 156.0 + ((d.lamp - 1.0) * 5.0).min(99.0) } else { d.lamp * 155.0 };
                    o.extend([d.metal * 255.0, d.rough * 255.0, d.sky * 255.0, lamp, d.coat * 255.0].map(|x| (x + 0.5) as u8));
                }
                for t in &p.tris {
                    o.extend(t.to_le_bytes());
                }
            }
        }
        o
    }

    /// Nothing for bytes that are cut short.
    #[must_use]
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Option<&[u8]> { let r = b.get(at..at.checked_add(n)?)?; at += n; Some(r) };
        let int = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let n = int(take(4)?);
        let mut pages = vec![];
        for _ in 0..n {
            let (wide, high) = (int(take(4)?), int(take(4)?));
            let l = (wide as usize).checked_mul(high as usize)?.checked_mul(4)?;
            pages.push(Page { wide, high, color: take(l)?.to_vec(), bend: take(l)?.to_vec(), shine: take(l)?.to_vec() });
        }
        let n = int(take(4)?);
        let mut steps = vec![];
        for _ in 0..n {
            let mut s = vec![];
            for _ in 0..int(take(4)?) {
                let h: Vec<u32> = take(20)?.chunks_exact(4).map(int).collect();
                let f: Vec<f32> = take(40)?.chunks_exact(4).map(|b| f32::from_bits(int(b))).collect();
                let dots = take((h[3] as usize).checked_mul(PACKED)?)?.chunks_exact(PACKED).map(|c| {
                    let x = |i: usize| f[i] + f32::from(u16::from_le_bytes([c[2 * i], c[2 * i + 1]])) / 65535.0 * f[5 + i];
                    let b = |i: usize| f32::from(c[10 + i]) / 255.0;
                    let q = |i: usize| b(i) * b(i);
                    let n = Vec3::new(b(0) * 2.0 - 1.0, b(1) * 2.0 - 1.0, b(2) * 2.0 - 1.0).normalize_or(Vec3::Y);
                    let lamp = f32::from(c[20]);
                    Dot { pos: [x(0), x(1), x(2)], uv: [x(3), x(4)], normal: n.to_array(), color: [q(3), q(4), q(5), q(6)], metal: b(7), rough: b(8), sky: b(9), lamp: if lamp > 155.5 { 1.0 + (lamp - 156.0) / 5.0 } else { lamp / 155.0 }, coat: b(11) }
                }).collect();
                let tris = take((h[4] as usize).checked_mul(4)?)?.chunks_exact(4).map(int).collect();
                s.push(Piece { bone: h[0] as u16, page: h[1] as u16, clear: h[2] == 1, dots, tris });
            }
            steps.push(s);
        }
        (at == b.len()).then_some(Self { pages, steps })
    }
}

/// Where each shape's finish is found.
#[derive(Clone, Copy)]
enum Place {
    Plain,
    /// Page, metres of a repeat, kept in the middle of the piece.
    Repeats(u16, [f32; 2], bool),
    /// Page, its corner and size in shares of the page.
    Whole(u16, [f32; 4]),
}

struct Book {
    pages: Vec<Page>,
    /// By shape.
    place: Vec<Place>,
}

/// Width of the page that holds the designs, texels.
const SHEET: usize = 2048;

impl Book {
    fn new(model: &Model) -> Self {
        struct Job { shape: usize, seed: u32, sort: Sort, paint: Option<Paint> }
        let mut jobs: Vec<Job> = vec![];
        let mut known: HashMap<(Kind, [u32; 3], [i32; 2], u32), usize> = HashMap::new();
        let mut of: Vec<Option<usize>> = vec![None; model.shapes.len()];
        for (i, s) in model.shapes.iter().enumerate() {
            let sort = sort(s);
            let tint = s.finish.tint.map(f32::to_bits);
            let (size, vary) = match sort {
                Sort::Plain => continue,
                Sort::Repeats(..) => ([0, 0], 0),
                // designs of nearly the same size are one design, in three cuts
                Sort::Whole(_) => { let h = look::reach(s); ([(h.x / 0.006).round() as i32, (h.y / 0.006).round() as i32], i as u32 % if s.finish.kind == Kind::Marquetry { 3 } else { 1 }) }
            };
            let k = *known.entry((s.finish.kind, tint, size, vary)).or_insert_with(|| { jobs.push(Job { shape: i, seed: 7 + vary * 13, sort, paint: None }); jobs.len() - 1 });
            of[i] = Some(k);
        }
        spread(&mut jobs, |j| {
            let s = &model.shapes[j.shape];
            j.paint = Some(match j.sort {
                Sort::Plain => return,
                Sort::Repeats(m, n, mid) => {
                    // a big enough piece of the same stuff, lying flat
                    let big = Shape { name: String::new(), mesh: Mesh::default(), finish: s.finish, half: Vec3::new(m[0] * 1.5, m[1] * 1.2, 0.01) };
                    let more = [n[0] * 5 / 4, n[1] * 5 / 4].map(|x| x as usize);
                    let start = if mid { Vec2::ZERO } else { Vec2::new(-m[0] * 0.6, -m[1] * 0.6) };
                    Paint::of(&big, j.seed, more[0], more[1], |a, b| start + Vec2::new(a * 1.25 * m[0], b * 1.25 * m[1]), m[0] / n[0] as f32).closed(n[0] as usize, n[1] as usize)
                }
                Sort::Whole(px) => {
                    let h = look::reach(s);
                    let n = [(h.x, SHEET - 4), (h.y, 4096)].map(|(x, most)| ((2.0 * x / px).ceil() as usize).clamp(4, most));
                    Paint::of(s, j.seed, n[0], n[1], |a, b| Vec2::new((2.0 * a - 1.0) * h.x, (2.0 * b - 1.0) * h.y), px)
                }
            });
        });
        let mut pages = vec![Page { wide: 4, high: 4, color: vec![255; 64], bend: [128, 128, 255, 255].repeat(16), shine: [0, 255, 255, 255].repeat(16) }];
        // designs go on shelves, tallest first, with a rim of two texels each
        let mut order: Vec<usize> = (0..jobs.len()).filter(|&k| matches!(jobs[k].sort, Sort::Whole(_))).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(jobs[k].paint.as_ref().map_or(0, |p| p.high)));
        let (mut x, mut y, mut row) = (0, 0, 0);
        let mut spots: Vec<(usize, usize, usize)> = vec![];
        for k in order {
            let p = jobs[k].paint.as_ref().expect("painted");
            if x + p.wide + 4 > SHEET {
                (x, y, row) = (0, y + row, 0);
            }
            spots.push((k, x + 2, y + 2));
            x += p.wide + 4;
            row = row.max(p.high + 4);
        }
        let high = (y + row).next_multiple_of(4).max(4);
        let mut places: Vec<Place> = vec![Place::Plain; jobs.len()];
        if !spots.is_empty() {
            let mut sheet = Page { wide: SHEET as u32, high: high as u32, color: vec![0; SHEET * high * 4], bend: [128, 128, 255, 255].repeat(SHEET * high), shine: [0, 255, 255, 255].repeat(SHEET * high) };
            for (k, x, y) in spots {
                let p = jobs[k].paint.as_ref().expect("painted");
                let own = p.page();
                for j in 0..p.high + 4 {
                    for i in 0..p.wide + 4 {
                        let from = (j.saturating_sub(2).min(p.high - 1) * p.wide + i.saturating_sub(2).min(p.wide - 1)) * 4;
                        let to = ((y + j - 2) * SHEET + x + i - 2) * 4;
                        for (a, b) in [(&mut sheet.color, &own.color), (&mut sheet.bend, &own.bend), (&mut sheet.shine, &own.shine)] {
                            a[to..to + 4].copy_from_slice(&b[from..from + 4]);
                        }
                    }
                }
                places[k] = Place::Whole(1, [x as f32 / SHEET as f32, y as f32 / high as f32, p.wide as f32 / SHEET as f32, p.high as f32 / high as f32]);
            }
            pages.push(sheet);
        }
        for (k, j) in jobs.iter().enumerate() {
            if let Sort::Repeats(m, _, mid) = j.sort {
                places[k] = Place::Repeats(pages.len() as u16, m, mid);
                pages.push(j.paint.as_ref().expect("painted").page());
            }
        }
        Self { pages, place: of.into_iter().map(|k| k.map_or(Place::Plain, |k| places[k])).collect() }
    }
}

/// A shape at one step of detail: corners without light yet.
fn cut(s: &Shape, place: Place, step: &Step) -> Option<(Vec<Dot>, Vec<u32>)> {
    if s.half.max_element() < step.least {
        return None;
    }
    // small things may lose a seventh of their size at most
    let fine = step.fine.min(s.half.max_element() * 0.15);
    // and table silver must not be pressed flat: its two sides would change places
    let fine = if s.finish.kind == Kind::Nickel || s.finish.kind == Kind::Steel { fine.min((s.half.min_element() * 0.5).max(0.0003)) } else { fine };
    // a folded napkin keeps its folds
    let fine = if s.finish.kind == Kind::Linen && s.half.max_element() < 0.1 { fine.min(0.0005) } else { fine };
    let mesh = split(&thinned(&s.mesh, f64::from(fine)), step.long);
    if mesh.tris.is_empty() {
        return None;
    }
    // a pipe left with seven sides is still round to the light; hexagons stay sharp
    let normals = corner_normals(&mesh, 58.0);
    let k = s.finish.kind;
    let mut dots: Vec<Dot> = vec![];
    let mut tris = vec![];
    let mut own: HashMap<(u32, [i32; 3], [i32; 2]), u32> = HashMap::new();
    for (t, n) in mesh.tris.iter().zip(&normals) {
        let p = t.map(|i| mesh.points[i as usize]);
        let face = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or(Vec3::Y);
        for c in 0..3 {
            let uv = match place {
                Place::Plain => Vec2::ZERO,
                Place::Repeats(_, m, true) => look::laid(s, p[c], n[c]) / Vec2::from(m),
                Place::Repeats(_, m, false) => look::wrapped(s, p[c], face) / Vec2::from(m),
                Place::Whole(_, r) => {
                    let h = look::reach(s).max(Vec2::splat(1e-4));
                    let q = (look::flat(s, p[c]) / h * 0.5 + 0.5).clamp(Vec2::ZERO, Vec2::ONE);
                    Vec2::new(r[0] + q.x * r[2], r[1] + q.y * r[3])
                }
            };
            let key = (t[c], (n[c] * 200.0).round().as_ivec3().to_array(), (uv * 4096.0).round().as_ivec2().to_array());
            let i = *own.entry(key).or_insert_with(|| {
                // the pages hold the whole finish; elsewhere the corner carries it
                let l = shade(s, 7, p[c], n[c], if matches!(place, Place::Plain) && step.painted { 0.01 } else { 0.08 });
                let plain = matches!(place, Place::Plain);
                let glow = l.glow.max_element();
                let base = if glow > 0.0 { l.glow / glow } else { l.base };
                dots.push(Dot {
                    pos: p[c].to_array(),
                    normal: n[c].to_array(),
                    uv: uv.to_array(),
                    color: if plain { [base.x, base.y, base.z, opacity(k, &l)] } else { [1.0; 4] },
                    metal: if plain { l.metal } else { 1.0 },
                    rough: if plain { gloss(&l) } else { 1.0 },
                    sky: 1.0,
                    lamp: if glow > 0.0 { 1.0 + glow } else { 0.0 },
                    coat: l.coat,
                });
                dots.len() as u32 - 1
            });
            tris.push(i);
        }
    }
    Some((dots, tris))
}

fn step(model: &Model, rest: &[Affine3A], book: &Book, air: &Air, lamps: &[Lamp], step: &Step) -> Vec<Piece> {
    // each shape once
    let mut cuts: Vec<(usize, Option<(Vec<Dot>, Vec<u32>)>)> = (0..model.shapes.len()).map(|i| (i, None)).collect();
    spread(&mut cuts, |(i, c)| *c = cut(&model.shapes[*i], if step.painted { book.place[*i] } else { Place::Plain }, step));
    // then every piece in its place
    let mut index: HashMap<(u16, u16, bool), usize> = HashMap::new();
    let mut out: Vec<Piece> = vec![];
    for p in &model.placed {
        let i = p.shape as usize;
        let Some((dots, tris)) = &cuts[i].1 else { continue };
        let place = if step.painted { book.place[i] } else { Place::Plain };
        let page = match place { Place::Plain => 0, Place::Repeats(k, ..) | Place::Whole(k, _) => k };
        let see = clear(model.shapes[i].finish.kind);
        // from far off panes are dark, and need no blending
        let see = see && step.painted;
        let k = *index.entry((p.bone, page, see)).or_insert_with(|| { out.push(Piece { bone: p.bone, page, clear: see, ..Piece::default() }); out.len() - 1 });
        let to = &mut out[k];
        let first = to.dots.len() as u32;
        // no two boards alike: each starts elsewhere on the page and has its own tone
        let (slip, tone) = match place {
            Place::Repeats(_, _, false) => (Vec2::new(chance(p.seed, 3), chance(p.seed, 4)), 0.84 + 0.32 * chance(p.seed, 5)),
            _ => (Vec2::ZERO, 1.0),
        };
        let turn = p.at.matrix3.inverse().transpose();
        let mirror = p.at.matrix3.determinant() < 0.0;
        to.dots.extend(dots.iter().map(|d| {
            let n = (turn * bevy_math::Vec3A::from(d.normal)).normalize_or(bevy_math::Vec3A::Y);
            Dot { pos: p.at.transform_point3(d.pos.into()).to_array(), normal: n.to_array(), uv: [d.uv[0] + slip.x, d.uv[1] + slip.y], color: [d.color[0] * tone, d.color[1] * tone, d.color[2] * tone, if see { d.color[3] } else { 1.0 }], ..*d }
        }));
        for t in tris.chunks_exact(3) {
            let t = if mirror { [t[0], t[2], t[1]] } else { [t[0], t[1], t[2]] };
            to.tris.extend(t.map(|i| i + first));
        }
    }
    // light
    let inward: Vec<Vec<Vec3>> = out.iter().map(inward).collect();
    let mut slices: Vec<(u16, &mut [Dot], &[Vec3])> = out.iter_mut().zip(&inward).flat_map(|(p, i)| { let b = p.bone; p.dots.chunks_mut(4096).zip(i.chunks(4096)).map(move |(c, i)| (b, c, i)) }).collect();
    let next = std::sync::Mutex::new(slices.iter_mut());
    std::thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| loop {
                let Some((bone, dots, inward)) = next.lock().expect("no panic").next() else { break };
                let at = rest[*bone as usize];
                for (d, i) in dots.iter_mut().zip(*inward) {
                    light(d, *i, &at, air, lamps, step.painted);
                }
            });
        }
    });
    out
}

/// Directions over the whole sphere, evenly.
fn round_about(k: usize, n: usize) -> Vec3 {
    let y = 1.0 - 2.0 * (k as f32 + 0.5) / n as f32;
    let a = k as f32 * 2.399_963;
    let r = (1.0 - y * y).sqrt();
    Vec3::new(r * a.cos(), y, r * a.sin())
}

/// For each corner a short step onto the faces that meet there: corners themselves often sit
/// inside a wall.
fn inward(p: &Piece) -> Vec<Vec3> {
    // way in, and how far it goes
    let mut sum = vec![(Vec3::ZERO, 0.0f32); p.dots.len()];
    for t in p.tris.chunks_exact(3) {
        let q = [t[0], t[1], t[2]].map(|i| Vec3::from(p.dots[i as usize].pos));
        let mid = (q[0] + q[1] + q[2]) / 3.0;
        for (i, q) in t.iter().zip(q) {
            let s = &mut sum[*i as usize];
            s.0 += (mid - q).normalize_or_zero();
            s.1 = s.1.max(mid.distance(q));
        }
    }
    // in the middle of a side the ways cancel out
    sum.iter().map(|(s, far)| if s.length_squared() > 0.09 { s.normalize() * far.min(VOXEL * 2.2) } else { Vec3::ZERO }).collect()
}

fn light(d: &mut Dot, inward: Vec3, at: &Affine3A, air: &Air, lamps: &[Lamp], careful: bool) {
    let p = at.transform_point3(Vec3::from(d.pos) + inward);
    let n = at.transform_vector3(d.normal.into()).normalize_or(Vec3::Y);
    // out of what it lies on
    let from = [1.8, 2.5, 3.3].map(|k| p + n * (VOXEL * k)).into_iter().find(|q| air.open(*q, Vec3::X * 1e-3)).unwrap_or(p + n * (VOXEL * 1.8));
    // the sky: half from above, with what comes up off the land counting less
    let count = if careful { 20 } else { 12 };
    let (mut seen, mut all) = (0.0f32, 0.0f32);
    for k in 0..count {
        let r = round_about(k, count);
        let g = r.dot(n);
        if g <= 0.02 {
            continue;
        }
        let g = g * (0.75 + 0.25 * r.y);
        all += g;
        if air.open(from, r * 3.0) {
            seen += g;
        }
    }
    d.sky = (seen / all.max(1e-3)).clamp(0.0, 1.0);
    if d.lamp >= 1.0 {
        return;
    }
    let (mut sum, mut near) = (0.0f32, 0.0f32);
    for l in lamps {
        let to = l.at - from;
        let r2 = to.length_squared();
        if r2 > 5.0 * 5.0 {
            continue;
        }
        let e = l.power / (r2 + 0.02);
        let r = r2.sqrt();
        // up to the lamp's own fittings
        let open = r < 0.18 || air.open(from, to * ((r - 0.16) / r));
        if open {
            sum += e * (n.dot(to) / r.max(1e-3)).max(0.0);
            // what the walls throw back
            near += e;
        }
    }
    // a painted room gives back about a third of its light from everywhere
    d.lamp = ((sum + near * 0.30) * 95.0).min(0.98);
}

/// A finish for places that need one without a model at hand.
#[must_use]
pub fn swatch(f: Finish) -> [f32; 3] {
    let s = Shape { name: String::new(), mesh: Mesh::default(), finish: f, half: Vec3::new(0.3, 0.2, 0.01) };
    shade(&s, 7, Vec3::ZERO, Vec3::Z, 0.1).base.to_array()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{boxed, shift, v};
    use crate::train::Stock;

    #[test]
    fn lamplight_stays_in_its_room() {
        let mut m = Model::default();
        // a closed box with a lamp in it, and a slab outside
        for (a, b) in [(v(-1.0, -0.05, -1.0), v(1.0, 0.0, 1.0)), (v(-1.0, 2.0, -1.0), v(1.0, 2.05, 1.0)), (v(-1.05, 0.0, -1.0), v(-1.0, 2.0, 1.0)), (v(1.0, 0.0, -1.0), v(1.05, 2.0, 1.0)), (v(-1.0, 0.0, -1.05), v(1.0, 2.0, -1.0)), (v(-1.0, 0.0, 1.0), v(1.0, 2.0, 1.05))] {
            m.put("wall", boxed(a, b, 0.0), look::of::OAK);
        }
        m.put("lamp", boxed(v(-0.05, 1.5, -0.05), v(0.05, 1.6, 0.05), 0.0), look::finish(Kind::Glow, 12.0, 8.0, 4.0));
        m.many("slab", boxed(v(-0.5, 0.0, -0.5), v(0.5, 0.05, 0.5), 0.0), look::of::OAK, [shift(3.0, 0.0, 0.0)]);
        let l = Lite::new(&m, &[], &STEPS[..1]);
        let all: Vec<&Dot> = l.steps[0].iter().flat_map(|p| &p.dots).collect();
        let inside: Vec<&&Dot> = all.iter().filter(|d| d.pos[1].abs() < 0.001 && d.normal[1] > 0.9 && d.pos[0].abs() < 1.01).collect();
        assert!(!inside.is_empty() && inside.iter().all(|d| d.lamp > 0.0 && d.sky < 0.1), "{:?}", inside.iter().map(|d| (d.pos, d.normal, d.lamp, d.sky)).filter(|d| d.2 == 0.0).collect::<Vec<_>>());
        let out: Vec<&&Dot> = all.iter().filter(|d| d.pos[0] > 2.0 && d.normal[1] > 0.9).collect();
        assert!(out.iter().all(|d| d.lamp == 0.0 && d.sky > 0.6), "{:?}", out.iter().map(|d| (d.lamp, d.sky)).collect::<Vec<_>>());
    }

    #[test]
    fn a_carriage_gets_light_and_survives_its_file() {
        let m = Stock::Saloon.build();
        let l = Lite::new(&m, &crate::carriage::pose(0.0, [0.0; 2]), &STEPS);
        let count: Vec<usize> = l.steps.iter().map(|s| s.iter().map(|p| p.tris.len() / 3).sum()).collect();
        eprintln!("{} corners", l.steps[0].iter().map(|p| p.dots.len()).sum::<usize>());
        eprintln!("{} triangles become {count:?}; {} pages, {} texels; pieces {:?}", m.triangles(), l.pages.len(), l.pages.iter().map(|p| p.wide * p.high).sum::<u32>(), l.steps.iter().map(Vec::len).collect::<Vec<_>>());
        // a third of the finest step is carving; only the car one is in ever shows it
        assert!(count[0] < 1_600_000 && count[1] < 600_000 && count[2] < 120_000 && count[3] < 15_000, "{count:?}");
        assert!(l.steps.iter().flatten().all(|p| p.tris.iter().all(|i| (*i as usize) < p.dots.len()) && (p.page as usize) < l.pages.len()));
        let b = l.to_bytes();
        let back = Lite::from_bytes(&b).expect("a whole file");
        assert_eq!(back.pages, l.pages);
        for (p, q) in l.steps.iter().flatten().zip(back.steps.iter().flatten()) {
            assert_eq!((p.bone, p.page, p.clear, &p.tris), (q.bone, q.page, q.clear, &q.tris));
            for (a, b) in p.dots.iter().zip(&q.dots) {
                assert!(Vec3::from(a.pos).distance(b.pos.into()) < 6e-4 && Vec3::from(a.normal).dot(b.normal.into()) > 0.999, "{a:?} {b:?}");
                assert!((a.lamp - b.lamp).abs() < 0.11 || a.lamp > 20.0, "{} {}", a.lamp, b.lamp);
            }
        }
        // written again it is the same file
        assert_eq!(back.to_bytes().len(), b.len());
        assert_eq!(Lite::from_bytes(&b[..b.len() - 3]), None);
    }
}

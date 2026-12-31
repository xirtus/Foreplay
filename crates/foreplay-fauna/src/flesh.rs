//! From flesh on bones to one closed, skinned skin.

use crate::coat::{Spot, noise, smooth};
use crate::gait::Pose;
use crate::lids::Eyeball;
use crate::muscle::{Column, Muscle, bulge, columns, relief};
use crate::plan::{Flesh, Lock, Plan, bone, dice};
use bevy_math::{Quat, UVec3, Vec2, Vec3, Vec4, uvec3, vec2, vec3};

#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    pub pos: Vec3,
    pub normal: Vec3,
    /// Linear colour.
    pub colour: Vec3,
    pub rough: f32,
    /// Length of the hair here, in metres; 0 where there is none. Less than 0
    /// is a feather or something else thin: its light comes from the side that
    /// is looked at.
    pub hair: f32,
    /// Which way the hair lies, along the skin.
    pub grain: Vec3,
    /// 0 is fixed to the animal; towards 1 it is hair that streams.
    pub loose: f32,
    pub bones: [u8; 4],
    pub weights: [f32; 4],
}

impl Vertex {
    /// Held by the four of these bones that pull hardest.
    pub(crate) fn held(&mut self, mut by: Vec<(u8, f32)>) {
        by.sort_by(|a, b| b.1.total_cmp(&a.1));
        let whole: f32 = by[..4].iter().map(|b| b.1).sum();
        for (k, &(b, w)) in by[..4].iter().enumerate() {
            (self.bones[k], self.weights[k]) = (b, w / whole);
        }
    }
}

/// Folds that come up in a face.
#[derive(Clone, Debug)]
pub(crate) struct Folds {
    pub(crate) by: Drawn,
    /// How high each vertex of the skin stands in them.
    pub(crate) high: Vec<f32>,
}

/// What draws them up.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Drawn {
    /// This jaw, wide open.
    Jaw(usize),
    /// The left and the right upper lip: each a bone and how far it goes.
    Lips([(usize, f32); 2]),
}

/// A grown animal at rest, ready to be skinned.
#[derive(Clone, Debug, Default)]
pub struct Body {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// The vertices that are locks of hair, seven to a lock: see [`Body::furred`].
    pub locks: Vec<std::ops::Range<u32>>,
    /// Where each bone starts at rest. A posed bone is a turn and a new start:
    /// a point goes to `start + turn * (point - rest)`.
    pub rest: Vec<Vec3>,
    /// The muscles under the skin. They move it: see [`Body::posed`].
    pub muscles: Vec<Muscle>,
    /// Which muscles lie under each vertex of the skin.
    pub(crate) under: Vec<Column>,
    /// Where each lock grows: the corners of its triangle, and the share of each.
    pub(crate) roots: Vec<([u32; 3], [f32; 3])>,
    /// How far each vertex of the skin stands up in folds with a face drawn up.
    pub(crate) folds: Option<Folds>,
    /// The eyes, to draw with `foreplay_eyes`.
    pub eyes: Vec<Eyeball>,
    /// The lower half of a bill, for [`Body::with_face`]: its vertices with how
    /// far each goes with it, and where it hinges.
    pub(crate) bill: Option<(Vec<(u32, f32)>, Vec3)>,
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k.max(1e-6);
    a.min(b) - h * h * k * 0.25
}

impl Flesh {
    pub(crate) fn distance(&self, p: Vec3) -> f32 {
        self.widening(p, self.wide)
    }

    /// The same of a part that starts out as wide as `from`.
    fn widening(&self, p: Vec3, from: f32) -> f32 {
        if self.wide < 0.0 {
            return self.masked(p);
        }
        let ab = self.b - self.a;
        let long = ab.length().max(1e-5);
        let x = (p - self.a).dot(ab) / long;
        // Leaned over by the taper, so that it touches the balls at its ends
        // without a crease.
        let away = (p - self.a - ab * (x / long)).length();
        let s = ((self.rb - self.ra) / long).clamp(-0.95, 0.95);
        let t = ((x + away * s / (1.0 - s * s).sqrt()) / long).clamp(0.0, 1.0);
        let r = self.ra + (self.rb - self.ra) * t;
        let v = p - (self.a + ab * t);
        let wide = from + (self.wide - from) * t;
        let round = vec3(v.x / wide, v.y, v.z).length();
        if round < 1e-6 {
            return -r * wide.min(1.0);
        }
        (round - r) * (v.length() / round)
    }

    /// Which way is out of it, about.
    fn out(&self, p: Vec3) -> Vec3 {
        let ab = self.b - self.a;
        let t = ((p - self.a).dot(ab) / ab.length_squared().max(1e-10)).clamp(0.0, 1.0);
        let v = p - (self.a + ab * t);
        vec3(v.x / (self.wide * self.wide), v.y, v.z).normalize_or_zero()
    }
}

/// Which way is out of the skin: only worked out where parts melt.
#[derive(Clone, Copy)]
enum Out<'a> {
    Of(&'a Flesh),
    Mixed(Vec3),
}

/// The skin over some parts, seen from one point: how far it is, which way is
/// out of it, and how far the parts under it are to lie flush, 0 to 1.
#[derive(Clone, Copy)]
struct Over<'a> {
    far: f32,
    out: Out<'a>,
    flush: f32,
}

impl<'a> Over<'a> {
    fn of(f: &'a Flesh, p: Vec3) -> Self {
        Self { far: f.distance(p), out: Out::Of(f), flush: f32::from(u8::from(f.flush)) }
    }

    fn out(&self, p: Vec3) -> Vec3 {
        match self.out {
            Out::Of(f) => f.out(p),
            Out::Mixed(v) => v.normalize_or_zero(),
        }
    }

    /// Melted into another one, over `k`. A crease between them is filled over
    /// the same length of skin however sharp it is. So where they lie flush, and
    /// there is no crease, nothing is added.
    fn melt(self, other: Self, k: f32, p: Vec3) -> Self {
        // Which way is out turns over a little way even where nothing is melted.
        // If it jumped, the next part melted on would leave pits in the skin.
        let gap = self.far - other.far;
        let turn = k.max(TURN);
        if gap.abs() >= turn {
            return if gap < 0.0 { self } else { other };
        }
        let on = 0.5 + 0.5 * gap / turn;
        let flush = self.flush + (other.flush - self.flush) * on;
        if flush == 0.0 {
            // Nobody will ask which way is out.
            let out = if gap < 0.0 { self.out } else { other.out };
            return Self { far: smin(self.far, other.far, k), out, flush };
        }
        let (a, b) = (self.out(p), other.out(p));
        // Twice the sine of half the angle between them.
        let crease = 1.0 + ((a - b).length().min(1.0) - 1.0) * self.flush * other.flush;
        Self { far: smin(self.far, other.far, k * crease), out: Out::Mixed(a.lerp(b, on)), flush }
    }
}

/// How far a place is outside all of it. Pieces with a softness below 0 go on
/// where the one before them ended: together they are one part, with no seam.
pub(crate) fn field(flesh: &[Flesh], p: Vec3) -> f32 {
    let (mut d, mut last) = (None::<Over>, None::<(&Flesh, Over, f32)>);
    for f in flesh {
        // Short pieces of one curve widen and harden along it. Each the same from
        // end to end, they would stand on each other in steps.
        let (from, first) = match last {
            Some((was, ..)) if f.flush && f.soft < 0.0 && was.b == f.a && was.wide > 0.0 && f.wide > 0.0 => {
                let own = smooth(0.035, 0.050, f.a.distance(f.b));
                (was.wide + (f.wide - was.wide) * own, was.soft.abs() + (f.soft.abs() - was.soft.abs()) * own)
            }
            _ => (f.wide, f.soft.abs()),
        };
        let along = ((p - f.a).dot(f.b - f.a) / f.a.distance_squared(f.b).max(1e-10)).clamp(0.0, 1.0);
        let mut own = Over { far: f.widening(p, from), ..Over::of(f, p) };
        let mut soft = first + (f.soft.abs() - first) * along;
        // One that goes on where the last one ends is one part with it. Melted
        // into it like any other, it would swell where they meet, and a back
        // would run in waves.
        if let Some((was, far, melts)) = last {
            if f.soft < 0.0 && was.b == f.a {
                let near = smooth(-0.02, 0.02, own.far - far.far);
                soft += (melts - soft) * near;
                // Short pieces of one curve have no corner to round, long ones a wide one.
                let long = f.a.distance(f.b);
                let joint = if f.flush { JOINT * (long / 0.1).max(1.0) } else { JOINT };
                own = far.melt(own, joint * smooth(0.020, 0.035, long), p);
            } else {
                d = Some(d.map_or(far, |d| d.melt(far, melts, p)));
            }
        }
        last = Some((f, own, soft));
    }
    if let Some((_, own, soft)) = last {
        d = Some(d.map_or(own, |d| d.melt(own, soft, p)));
    }
    d.map_or(1.0, |d| d.far.min(1.0))
}

/// [`field`] around one place, asked many times: parts too far off to change the answer there are
/// left out of it. The answer is the same, but for the last bit now and then.
pub(crate) struct Around<'a> {
    all: &'a [Flesh],
    near: Vec<Flesh>,
    middle: Vec3,
    wide: f32,
    outside: f32,
    /// Who is asked about other places, if not everybody.
    larger: Option<&'a Around<'a>>,
}

impl<'a> Around<'a> {
    /// For places up to `wide` from the `middle` and `outside` the skin; for others everybody is asked.
    pub fn new(all: &'a [Flesh], middle: Vec3, wide: f32, outside: f32) -> Self {
        // No part is nearer than this to the middle. A head traced from pictures is not round: it always counts.
        let least = |f: &Flesh| {
            let ab = f.b - f.a;
            let t = ((middle - f.a).dot(ab) / ab.length_squared().max(1e-10)).clamp(0.0, 1.0);
            if f.wide < 0.0 { f32::MIN } else { middle.distance(f.a + ab * t) - f.span() - wide - outside }
        };
        let gaps: Vec<f32> = all.iter().map(least).collect();
        // As far as two parts can feel each other, with others in between.
        let soft = |parts: &[Flesh]| parts.iter().map(|f| f.soft.abs()).fold(TURN, f32::max);
        let between = all.iter().zip(&gaps).filter(|(_, gap)| **gap < 0.10).map(|(f, _)| f.soft.abs()).fold(TURN, f32::max);
        let mut near = Vec::new();
        let mut from = 0;
        while from < all.len() {
            // What is one part stays one, from its first close piece to its last.
            let mut to = from + 1;
            while to < all.len() && all[to].soft < 0.0 && all[to - 1].b == all[to].a {
                to += 1;
            }
            let part = &all[from..to];
            let reach = 0.03 + soft(part) + 2.0 * between;
            let close = |gap: &f32| *gap < reach;
            if let (Some(first), Some(last)) = (gaps[from..to].iter().position(close), gaps[from..to].iter().rposition(close)) {
                near.extend_from_slice(&part[first..=last]);
            }
            from = to;
        }
        Self { all, near, middle, wide, outside, larger: None }
    }

    /// The same for a smaller place inside this one.
    pub fn closer<'b>(&'b self, middle: Vec3, wide: f32) -> Around<'b> {
        let inside = middle.distance(self.middle) + wide <= self.wide;
        Around::new(if inside { &self.near } else { self.all }, middle, wide, self.outside).within(self)
    }

    fn within(self, larger: &'a Self) -> Self {
        Self { larger: Some(larger), ..self }
    }

    pub fn field(&self, p: Vec3) -> f32 {
        if p.distance_squared(self.middle) <= self.wide * self.wide {
            let d = field(&self.near, p);
            if d <= self.outside {
                return d;
            }
        }
        self.larger.map_or_else(|| field(self.all, p), |l| l.field(p))
    }

    pub fn slope(&self, p: Vec3) -> Vec3 {
        steepest(p, |p| self.field(p))
    }
}

/// Over how much of a difference in distance the way out turns, at least, in metres.
const TURN: f32 = 0.010;

/// How softly parts run on into each other that are one, in metres.
const JOINT: f32 = 0.010;

/// A hollow of this width is a fold in furred skin, not a mouth or a nostril:
/// nothing in it is wet.
pub(crate) const FOLD: f32 = 1.001;

/// The flesh with its hollows cut out.
pub(crate) fn carved(flesh: &[Flesh], hollows: &[Flesh], p: Vec3) -> f32 {
    hollows
        .iter()
        .fold(field(flesh, p), |d, h| -smin(-d, h.distance(p), h.soft))
}

pub(crate) fn slope(flesh: &[Flesh], p: Vec3) -> Vec3 {
    steepest(p, |p| field(flesh, p))
}

pub(crate) fn steepest(p: Vec3, f: impl Fn(Vec3) -> f32) -> Vec3 {
    let e = 0.0015;
    let d = |v: Vec3| f(p + v * e) - f(p - v * e);
    vec3(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)) / (2.0 * e)
}

thread_local! {
    static HANDS: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// `f`, with whatever it grows on this thread worked out on at most `hands` cores, so that a game
/// can run beside it.
pub fn on_cores<T>(hands: usize, f: impl FnOnce() -> T) -> T {
    struct Back(usize);
    impl Drop for Back {
        fn drop(&mut self) {
            HANDS.set(self.0);
        }
    }
    let _back = Back(HANDS.replace(hands.max(1)));
    f()
}

/// How many cores to work on.
pub(crate) fn hands() -> usize {
    std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(HANDS.get())
}

/// `f` of every number below `count`, in order, worked out on [`hands`] cores.
pub(crate) fn each<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let hands = hands().min(count.max(1));
    if hands == 1 {
        return (0..count).map(f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    // Small shares, as some take far longer than others.
    let share = (count / (hands * 8)).max(1);
    let mut done: Vec<(usize, Vec<T>)> = std::thread::scope(|s| {
        let work = || {
            let mut mine = Vec::new();
            loop {
                let from = next.fetch_add(share, std::sync::atomic::Ordering::Relaxed);
                if from >= count {
                    return mine;
                }
                mine.push((from, (from..(from + share).min(count)).map(&f).collect()));
            }
        };
        let all: Vec<_> = (0..hands).map(|_| s.spawn(work)).collect();
        all.into_iter()
            .flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    done.sort_unstable_by_key(|d| d.0);
    done.into_iter().flat_map(|d| d.1).collect()
}

const BLOCK: usize = 8;

/// Surface nets: one vertex in every cell the skin passes through.
pub(crate) struct Net {
    size: [usize; 3],
    low: Vec3,
    cell: f32,
    value: Vec<f32>,
}

impl Net {
    /// A net over numbers that were measured elsewhere.
    pub(crate) fn of(size: [usize; 3], low: Vec3, cell: f32, value: Vec<f32>) -> Self {
        Self { size, low, cell, value }
    }

    fn index(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.size[0] * (y + self.size[1] * z)
    }

    pub(crate) fn sample(flesh: &[Flesh], hollows: &[Flesh], cell: f32) -> Self {
        let (mut low, mut high) = (Vec3::MAX, Vec3::MIN);
        for f in flesh {
            let r = Vec3::splat(f.span() + cell * 3.0);
            low = low.min(f.a.min(f.b) - r);
            high = high.max(f.a.max(f.b) + r);
        }
        let blocks = ((high - low) / (cell * BLOCK as f32)).ceil().as_uvec3();
        let size = [blocks.x, blocks.y, blocks.z].map(|n| n as usize * BLOCK + 1);
        let mut net = Self {
            size,
            low,
            cell,
            value: vec![1.0; size[0] * size[1] * size[2]],
        };
        let reach = cell * BLOCK as f32 * 0.5 * 3f32.sqrt() * 1.35;
        // Thin things blend less far.
        let soft = flesh.iter().map(|f| f.soft.abs()).fold(0.0, f32::max);
        let slack = (0.015 + 3.0 * soft).min(0.07);
        // Measured on all cores a few layers at a time, and written in order.
        let step = blocks.x * blocks.y * 4;
        for from in (0..blocks.element_product()).step_by(step.max(1) as usize) {
            let some = step.min(blocks.element_product() - from);
            let done = each(some as usize, |i| {
                let b = from + i as u32;
                let at = uvec3(
                    b % blocks.x,
                    b / blocks.x % blocks.y,
                    b / blocks.x / blocks.y,
                );
                let middle = low + (at.as_vec3() + 0.5) * cell * BLOCK as f32;
                let d = carved(flesh, hollows, middle);
                if d.abs() >= reach {
                    return (at, d, Vec::new());
                }
                let close = |f: &&Flesh| f.distance(middle) < reach + f.soft.abs() + slack;
                let near: Vec<Flesh> = flesh.iter().filter(close).copied().collect();
                let cut: Vec<Flesh> = hollows.iter().filter(close).copied().collect();
                if near.is_empty() {
                    return (at, d, Vec::new());
                }
                (at, d, net.measure(at, &near, &cut))
            });
            for (at, d, values) in done {
                net.fill(at, &values, d);
            }
        }
        net
    }

    /// The corners of a block, in order.
    fn corners(block: UVec3) -> impl Iterator<Item = [usize; 3]> {
        let [x, y, z] = block.to_array().map(|n| n as usize * BLOCK);
        (z..=z + BLOCK).flat_map(move |z| (y..=y + BLOCK).flat_map(move |y| (x..=x + BLOCK).map(move |x| [x, y, z])))
    }

    fn measure(&self, block: UVec3, near: &[Flesh], cut: &[Flesh]) -> Vec<f32> {
        let at = |[x, y, z]: [usize; 3]| self.low + vec3(x as f32, y as f32, z as f32) * self.cell;
        Self::corners(block).map(|c| carved(near, cut, at(c))).collect()
    }

    fn fill(&mut self, block: UVec3, values: &[f32], middle: f32) {
        for (k, [x, y, z]) in Self::corners(block).enumerate() {
            let i = self.index(x, y, z);
            // An edge shared with a block that measured it keeps that.
            if let Some(&v) = values.get(k) {
                self.value[i] = v;
            } else if self.value[i] == 1.0 {
                self.value[i] = middle;
            }
        }
    }

    pub(crate) fn skin(&self) -> (Vec<Vec3>, Vec<u32>) {
        let [nx, ny, nz] = self.size;
        let mut id = vec![u32::MAX; self.value.len()];
        // Layer by layer on all cores, put together in order.
        let layers = each(nz - 1, |z| {
            let mut found = Vec::new();
            for y in 0..ny - 1 {
                for x in 0..nx - 1 {
                    // Most cells lie wholly inside or outside. Only the signs can
                    // tell: a number may be large right beside the skin, where
                    // one block was measured and the next was not.
                    let i = self.index(x, y, z);
                    let row = |i: usize| (self.value[i] < 0.0) as u8 + (self.value[i + 1] < 0.0) as u8;
                    if matches!(row(i) + row(i + nx) + row(i + nx * ny) + row(i + nx + nx * ny), 0 | 8) {
                        continue;
                    }
                    let corner = |k: usize| {
                        let o = [k & 1, k >> 1 & 1, k >> 2];
                        let v = self.value[self.index(x + o[0], y + o[1], z + o[2])];
                        (v, vec3(o[0] as f32, o[1] as f32, o[2] as f32))
                    };
                    let (mut sum, mut n) = (Vec3::ZERO, 0.0);
                    for a in 0..8usize {
                        for axis in [1, 2, 4] {
                            if a & axis != 0 {
                                continue;
                            }
                            let ((va, pa), (vb, pb)) = (corner(a), corner(a | axis));
                            if (va < 0.0) != (vb < 0.0) {
                                sum += pa.lerp(pb, va / (va - vb));
                                n += 1.0;
                            }
                        }
                    }
                    if n > 0.0 {
                        let at = vec3(x as f32, y as f32, z as f32) + sum / n;
                        found.push((i, self.low + at * self.cell));
                    }
                }
            }
            found
        });
        let mut points = Vec::new();
        for (i, p) in layers.into_iter().flatten() {
            id[i] = points.len() as u32;
            points.push(p);
        }
        let step = [1, nx, nx * ny];
        let layers = each(nz - 2, |z| {
            let z = z + 1;
            let mut indices = Vec::new();
            for y in 1..ny - 1 {
                for x in 1..nx - 1 {
                    let i = self.index(x, y, z);
                    let inside = self.value[i] < 0.0;
                    for axis in 0..3 {
                        if inside == (self.value[i + step[axis]] < 0.0) {
                            continue;
                        }
                        let (u, v) = (step[(axis + 1) % 3], step[(axis + 2) % 3]);
                        let q = [id[i - u - v], id[i - v], id[i], id[i - u]];
                        let q = if inside { q } else { [q[3], q[2], q[1], q[0]] };
                        indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
                    }
                }
            }
            indices
        });
        let indices = layers.into_iter().flatten().collect();
        (points, indices)
    }
}

/// Along the skin, towards `way`.
pub(crate) fn lie(way: Vec3, n: Vec3) -> Vec3 {
    (way - n * way.dot(n))
        .try_normalize()
        .unwrap_or(n.any_orthonormal_vector())
}

/// The rim of a spotted hyena's ear, traced on a photograph from ahead, from
/// its lowest point to its tip: the outer edge and the inner one, each by how
/// far up the ear's own line it is and how far out from it, in lengths of it.
#[rustfmt::skip]
const HYENA_RIM: [[f32; 4]; 13] = [
    [-0.082, 0.384, -0.085, 0.368],
    [0.016, 0.677, -0.060, 0.200],
    [0.095, 0.844, -0.020, 0.020],
    [0.184, 0.959, 0.035, -0.160],
    [0.284, 1.023, 0.105, -0.320],
    [0.401, 1.020, 0.185, -0.460],
    [0.517, 0.937, 0.250, -0.560],
    [0.635, 0.806, 0.309, -0.622],
    [0.725, 0.730, 0.395, -0.595],
    [0.797, 0.597, 0.525, -0.480],
    [0.847, 0.385, 0.676, -0.349],
    [0.886, 0.133, 0.813, -0.186],
    [0.899, -0.017, 0.890, -0.049],
];

/// Both edges at a share of the way from the lowest point to the tip.
fn hyena_rim(s: f32) -> [Vec2; 2] {
    let at = s.clamp(0.0, 1.0) * (HYENA_RIM.len() - 1) as f32;
    let k = (at as usize).min(HYENA_RIM.len() - 2);
    let p = Vec4::from(HYENA_RIM[k]).lerp(Vec4::from(HYENA_RIM[k + 1]), at - k as f32);
    [vec2(p.x, p.y), vec2(p.z, p.w)]
}

impl Plan {
    /// How far a point of the standing animal is outside its skin, in metres;
    /// below 0 it is inside. For what is laid on it: a saddle, a pack, a rope.
    pub fn outside(&self, p: Vec3) -> f32 {
        if self.name == "elephant" && self.skin.size == 1.0 {
            return crate::elephant::hide().far(p);
        }
        field(&self.flesh, p)
    }

    /// Grow the animal. `cell` is the size of its smallest detail in metres:
    /// 0.005 for a close look, 0.02 for one across a meadow.
    pub fn grow(&self, cell: f32) -> Body {
        let mut body = self.grow_traced(cell);
        let deep = self.skin.deep_fur();
        for v in body.vertices.iter_mut().filter(|v| v.hair > 0.0) {
            v.colour *= deep;
        }
        body
    }

    /// The same for a picture that follows the light through every hair. Thick
    /// fur drinks light between its hairs: such a picture finds that by itself,
    /// a game has to be told.
    pub fn grow_traced(&self, cell: f32) -> Body {
        // Every animal is grown at the size it was drawn, so that a mouse gets
        // the same care as a horse.
        let k = self.skin.size;
        if k != 1.0 {
            let mut drawn = self.clone();
            drawn.scale(1.0 / k);
            drawn.skin.size = 1.0;
            let mut body = drawn.grow_traced(cell / k);
            body.scale(k);
            return body;
        }
        if self.name == "hippopotamus" {
            return crate::hippo::grow(self, cell);
        }
        if self.name == "elephant" {
            return crate::elephant::grow(self, cell);
        }
        if let Some(who) = crate::croc_body::who(self) {
            return crate::croc_body::grow(self, who, cell);
        }
        if let Some(kind) = crate::herp::who(self) {
            return crate::herp::grow(self, kind, cell);
        }
        let mut body = Body {
            rest: self.bones.iter().map(|b| b.head).collect(),
            ..Default::default()
        };
        let (points, indices) = Net::sample(&self.flesh, &self.hollows, cell).skin();
        body.indices = indices;
        // A camel keeps its water to itself.
        let (moist, lip) = match self.name {
            "dromedary" => (0.62, 0.62),
            "grey wolf" | "male grey wolf" | "coyote" | "red fox" | "cartoon fox" | "spotted hyena" | "dog" => (0.70, 0.60),
            _ if self.skin.stock.is_some() => (0.48, 0.80),
            _ if self.equine() => (0.50, 0.80),
            _ => (0.30, 1.0),
        };
        // The lips of a wolf are black, and run out to a point.
        let (full, thin) = match self.name {
            "grey wolf" | "male grey wolf" | "coyote" | "red fox" | "cartoon fox" | "spotted hyena" | "dog" => (1.0, 0.0018),
            "lion" => (0.95, 0.0022),
            // A pig shows none: only the line between them.
            "pig" => (0.80, 0.0018),
            _ => (0.92, 0.0068),
        };
        let lips = self.skin.wet();
        body.vertices = each(points.len(), |i| {
            let mut p = points[i];
            let mut n = Vec3::Y;
            // Only what lies close can have a hand in it.
            // Where many soft parts meet, the skin lies further out than any of
            // them: one left out would show as a step in it.
            let reach = field(&self.flesh, p) + if self.even() { 0.10 } else { 0.02 };
            let close = |f: &&Flesh| f.distance(p) < reach + f.soft.abs();
            let near: Vec<Flesh> = self.flesh.iter().filter(close).copied().collect();
            let shape = |p: Vec3| carved(&near, &self.hollows, p);
            for _ in 0..2 {
                n = steepest(p, shape);
                p -= n * (shape(p) / n.length_squared().max(0.25)).clamp(-cell, cell);
            }
            let mut v = self.dress(p, n.normalize_or(Vec3::Y));
            // Bare, wet skin in the nostrils and between the lips.
            let deep = -field(&near, p);
            // A horse's skin runs on over the rim of its nostril.
            let nostril = self.equine() && self.hollows[0].distance(p).min(self.hollows[6].distance(p)) < 0.012;
            let mut bare = if nostril { smooth(0.006, 0.014, deep) } else { smooth(0.0006, 0.0025, deep) };
            if self.hollows.iter().any(|h| h.wide == FOLD) {
                let to = |d: f32, h: &Flesh| if h.wide == FOLD { d } else { d.min(h.distance(p)) };
                bare *= smooth(0.003, 0.001, self.hollows.iter().fold(1.0, to));
            }
            // Between the thick fur of cheek and throat the skin is no mouth.
            if self.name == "red fox" {
                let cut = self.hollows.iter().map(|h| h.distance(p)).fold(1.0, f32::min);
                bare *= smooth(0.008, 0.003, cut);
            }
            let inner = (vec3(0.016, 0.009, 0.009) + lips * 0.12) * smooth(0.016, 0.001, deep);
            v.colour = v.colour.lerp(inner, bare);
            // Dark, moist skin along the lips and the rims of the nostrils.
            let rim = |h: &Flesh| {
                let wide = (h.ra * 2.4).clamp(thin, 0.0105) * lip;
                smooth(wide, wide * 0.29, h.distance(p))
            };
            let wet = self.hollows.iter().filter(|h| h.wide != FOLD).map(rim).fold(0.0, f32::max);
            let wet = bare.max(if nostril { 0.35 * wet } else { wet });
            v.colour = v
                .colour
                .lerp(lips, wet * (1.0 - bare) * full);
            v.hair *= 1.0 - wet;
            v.rough += (moist - v.rough) * wet;
            v
        });
        body.muscles = self.muscles();
        body.under = columns(&body.muscles, &body.vertices, &body.indices);
        let mut raised: Vec<f32> = body.under.iter().map(|c| self.lean * relief(c)).collect();
        if let Some(more) = crate::ridge::lift(self, &body.vertices) {
            raised.iter_mut().zip(more).for_each(|(r, m)| *r += m);
        }
        body.raise(&raised);
        let hard = self.mouthed(&mut body, cell);
        self.toed(&mut body);
        let fine = (0.004 / cell).clamp(0.15, 1.0);
        for (side, id) in [(1.0, bone::EAR_L), (-1.0, bone::EAR_R)] {
            self.ear(&mut body, side, id, fine);
        }
        for side in [1.0, -1.0] {
            self.eye(&mut body, side, fine);
        }
        for (i, lock) in self.locks.iter().enumerate() {
            self.lock(&mut body, lock, i as u64, fine);
        }
        self.trim(&mut body, fine);
        for branch in &self.antlers {
            self.antler(&mut body, branch, fine);
        }
        self.faced(&mut body, hard);
        body
    }

    /// A horse or its kin.
    pub(crate) fn equine(&self) -> bool {
        use foreplay_eyes::AnimalEye::{Horse, Zebra};
        matches!(self.sight, Horse | Zebra)
    }

    /// Whether the skin runs over all its soft parts without a line: on short
    /// hair every step shows.
    fn even(&self) -> bool {
        self.skin.stock.is_some() || self.equine() || self.masked().is_some() || self.sight == foreplay_eyes::AnimalEye::Camel
    }

    /// Bones, colour and hair for a point on the skin.
    pub(crate) fn dress(&self, pos: Vec3, normal: Vec3) -> Vertex {
        // The nearest bones share a point, softly.
        let mut pull = vec![0.0f32; self.bones.len()];
        let gaps: Vec<f32> = self.flesh.iter().map(|f| f.distance(pos)).collect();
        let least = gaps.iter().copied().fold(f32::MAX, f32::min);
        let mut on = (f32::MAX, 0);
        let cat = matches!(self.skin.wild, Some(crate::wild_coat::Wild::Cat(_)));
        for (f, &d) in self.flesh.iter().zip(&gaps) {
            // The skin of a cat hangs loose at its throat, and between its trunk
            // and its legs.
            let hangs = cat && ((bone::CHEST..=bone::HEAD).contains(&f.bone) || (bone::LEGS..bone::LEGS + 20).contains(&f.bone));
            // Short hair hides no fold, so a dog's skin gives over a wider place.
            let short = self.skin.dog.is_some() && f.bone != bone::HEAD
                || self.equine() && !matches!(f.bone, bone::HEAD | bone::NAPE);
            let sleek = matches!(self.skin.wild, Some(crate::wild_coat::Wild::Cat(crate::cat_coat::Cat::Lion | crate::cat_coat::Cat::Lioness)));
            let soft = if short { 0.42 } else if hangs && sleek { 0.55 } else if hangs { 0.35 } else { 0.22 };
            let give = 0.004 * self.skin.size + soft * f.ra.max(f.rb);
            // A thin tail would be pinched where it bends on the rump.
            let give = if cat && f.bone == bone::TAIL { give.max(0.022 * self.skin.size) } else { give };
            let w = (-(d - least) / give).exp();
            pull[f.bone] = pull[f.bone].max(w);
            if d < on.0 {
                on = (d, f.bone);
            }
        }
        // A brush that hangs beside the hocks does not pull at them, nor they at it.
        let hind = |id: usize| self.legs[2..].iter().any(|l| [l.lower, l.cannon, l.foot].contains(&id));
        if hind(on.1) {
            pull[bone::TAIL] = 0.0;
        } else if on.1 == bone::TAIL {
            pull.iter_mut().enumerate().filter(|(id, _)| hind(*id)).for_each(|(_, p)| *p = 0.0);
        }
        // How far a place lies under the jaw, on the throat of a cat: 0 to 1.
        let throat = if cat {
            let b = self.bones[bone::HEAD];
            let along = (b.tail - b.head).normalize();
            let deep = -(pos - b.head).dot(lie(Vec3::Y, along)) / b.head.distance(b.tail);
            smooth(0.42, 0.66, deep)
        } else {
            0.0
        };
        // However thick a lion's neck is, his face belongs to his skull.
        if cat && matches!(on.1, bone::NAPE | bone::NECK) {
            let b = self.bones[bone::HEAD];
            let along = b.tail - b.head;
            if (pos - b.head).dot(along) > 0.25 * along.length_squared() && throat < 0.5 {
                on.1 = bone::HEAD;
            }
        }
        // A skull is hard: only behind the eyes does the neck pull at its skin.
        // On jowls and a thick neck that hardness fades out, or it ends in a line.
        if on.1 == bone::HEAD || self.skin.stock.is_some() {
            let b = self.bones[bone::HEAD];
            let along = b.tail - b.head;
            let t = (pos - b.head).dot(along) / along.length_squared();
            let give = (1.0 - smooth(0.08, 0.32, t)).max(throat);
            let give = 1.0 - (1.0 - give) * pull[bone::HEAD];
            for (id, p) in pull.iter_mut().enumerate() {
                *p *= if id == bone::HEAD { 1.0 } else { give };
            }
        }
        let mut order: Vec<usize> = (0..pull.len()).collect();
        order.sort_by(|&a, &b| pull[b].total_cmp(&pull[a]));
        if self.even() {
            // Where more than four bones pull, the fifth is let go of slowly:
            // dropped at once it would leave a line in the skin.
            let fifth = pull[order[4]];
            pull.iter_mut().for_each(|p| *p = (*p - fifth).max(0.0));
        }
        let total: f32 = order[..4].iter().map(|&i| pull[i]).sum::<f32>().max(1e-9);
        let bones = [0, 1, 2, 3].map(|i| order[i] as u8);
        let weights = [0, 1, 2, 3].map(|i| pull[order[i]] / total);

        let way: Vec3 = bones
            .iter()
            .zip(weights)
            .map(|(&b, w)| {
                // A tail that curls carries its hair along the curl.
                let curl = b as usize == bone::TAIL && self.sight == foreplay_eyes::AnimalEye::Squirrel;
                let way = if curl { self.curl(pos) } else { self.hair_way(b as usize) };
                way * w
            })
            .sum();
        let brow = on.1 == bone::NAPE && self.skin.stock.is_some();
        let way = if on.1 == bone::HEAD || brow {
            // Straight back it would burst from the front of lips and chin like
            // a star: under the nose it hangs, over it it stands up.
            let head = self.bones[bone::HEAD];
            let (ahead, long) = (head.tail - head.head, head.head.distance(head.tail));
            let ahead = ahead / long;
            let up = lie(Vec3::Y, ahead);
            let under = smooth(0.02, -0.06, (pos - head.tail).dot(up) / long);
            let blunt = smooth(0.30, 0.75, normal.dot(ahead));
            // The brow of a boar stands up steeply: its hair goes the way of
            // the face, not of the neck behind it.
            let boar = self.name == "boar";
            let face = if boar { smooth(0.05, 0.45, normal.dot(ahead)) } else { 0.0 };
            // Over the crown it lies back along the skull. The way of the neck
            // runs against that of the face, and would leave a star between.
            let crown = if boar { smooth(-0.55, 0.0, normal.dot(ahead)) } else { 0.0 };
            let way = way.lerp(-ahead * way.length().max(0.5), crown);
            let way = way.lerp((up * 0.9 - ahead).normalize() * way.length(), face);
            way + up * way.length() * blunt * (0.5 - 1.6 * under)
        } else {
            way
        };
        let way = if let Some(who) = self.masked()
            && (on.1 == bone::HEAD || matches!(who, crate::cat_coat::Cat::Lion | crate::cat_coat::Cat::Bobcat | crate::cat_coat::Cat::Lynx) && matches!(on.1, bone::NAPE | bone::NECK))
        {
            self.skin.head_hair(who, pos, &self.bones)
        } else if matches!(on.1, bone::HEAD | bone::NAPE | bone::NECK | bone::CHEST) && self.name == "male grey wolf" {
            self.skin.wolf_hair(pos, way)
        } else {
            way
        };
        let mut spot = self.skin.at(pos, normal, on.1, &self.bones);
        if let Some(pad) = self.sole_of(on.1, pos, normal) {
            spot.colour = spot.colour.lerp(vec3(0.050, 0.036, 0.032), pad);
            spot.hair *= 1.0 - pad;
            spot.rough += (0.75 - spot.rough) * pad;
        }
        let Spot { colour, hair, rough } = spot;
        Vertex {
            pos,
            normal,
            colour,
            rough,
            hair,
            grain: lie(way, normal),
            loose: 0.0,
            bones,
            weights,
        }
    }

    /// The way the tail runs beside a point.
    fn curl(&self, pos: Vec3) -> Vec3 {
        let near = |f: &&Flesh| 1.0 / (f.distance(pos).max(0.0) + 0.02 * self.hip).powi(4);
        let tail = self.flesh.iter().filter(|f| f.bone == bone::TAIL);
        tail.map(|f| (f.b - f.a).normalize_or_zero() * near(&f)).sum::<Vec3>().normalize_or(Vec3::Y)
    }

    /// Hair lies from the nose back, down the neck, and down the legs.
    fn hair_way(&self, id: usize) -> Vec3 {
        let b = self.bones[id];
        let along = (b.tail - b.head).normalize_or(Vec3::NEG_Y);
        match id {
            bone::PELVIS => vec3(0.0, -0.55, -0.85),
            bone::LOIN | bone::CHEST => vec3(0.0, -0.45, -0.9),
            bone::NECK | bone::NAPE | bone::HEAD => -along,
            _ if self
                .legs
                .iter()
                .any(|l| l.blade == Some(id) || l.upper == id) =>
            {
                vec3(0.0, -0.8, -0.6)
            }
            _ => along,
        }
    }

    pub(crate) fn sheet(
        body: &mut Body,
        across: usize,
        along: usize,
        flip: bool,
        at: impl Fn(f32, f32) -> Vertex,
    ) {
        let base = body.vertices.len() as u32;
        for j in 0..=along {
            for i in 0..=across {
                body.vertices
                    .push(at(i as f32 / across as f32, j as f32 / along as f32));
            }
        }
        let row = across as u32 + 1;
        for j in 0..along as u32 {
            for i in 0..across as u32 {
                let a = base + j * row + i;
                let (b, c, d) = (a + 1, a + row, a + row + 1);
                let t = if flip {
                    [a, c, b, b, c, d]
                } else {
                    [a, b, c, b, d, c]
                };
                body.indices.extend(t);
            }
        }
    }

    /// A deer's ear is a leaf rolled into a cup.
    fn ear(&self, body: &mut Body, side: f32, id: usize, fine: f32) {
        let b = self.bones[id];
        let axis = b.tail - b.head;
        let (tall, up) = (axis.length(), axis.normalize());
        let cat = matches!(self.skin.wild, Some(crate::wild_coat::Wild::Cat(_)));
        // One that listens turns them to the front.
        let (out, own) = match self.name {
            // A wolf's is a triangle, broadest at its root.
            "grey wolf" | "male grey wolf" | "dog" => (0.30, Some((0.45, 0.28))),
            "coyote" => (0.10, Some((0.62, 0.30))),
            // Round as a plate, turned to the front.
            "spotted hyena" => (0.80, None),
            "red fox" | "cartoon fox" => (0.10, Some((0.54, 0.29))),
            // Round, and as broad as high.
            "raccoon" => (0.28, Some((0.36, 0.24))),
            "brown bear" | "polar bear" => (0.32, Some((0.38, 0.24))),
            // A broad leaf on a short stalk, with a soft point.
            "pig" => (0.35, Some((0.64, 0.08))),
            // Broad flaps with a blunt end.
            "buffalo" => (0.42, Some((0.30, 0.16))),
            // A hare's face out to the sides.
            "snowshoe hare" => (1.5, None),
            "red squirrel" => (1.8, None),
            // A broad leaf with a blunt end.
            "white-tailed doe" | "white-tailed buck" => (0.55, Some((0.46, 0.17))),
            // Nearly a disc.
            "house mouse" | "brown rat" => (0.55, Some((0.40, 0.22))),
            // A broad leaf, open to the front.
            "wildebeest" => (0.10, Some((0.55, 0.15))),
            "zebra" => (0.55, Some((0.36, 0.13))),
            // Broadest where it grows out of the head, and round at the tip.
            // Those of the big ones stand out to the sides.
            "lynx" | "bobcat" | "house cat" => (0.18, None),
            _ if cat => (1.10, None),
            _ => (0.55, None),
        };
        let open = lie(vec3(side * out, 0.0, 1.0), up);
        let across = up.cross(open);
        let k = self.skin.size;
        // A pig's cup is open above the skin, on a stalk.
        let sunk = if self.name == "pig" { -0.05 } else { 0.06 };
        // A horse's is a tube for its first part.
        let shut = 0.40 * (self.ear[1] - 2.35);
        // Broad ears are round at the tip.
        let blunt = 0.62 - 1.7 * (self.ear[0] - 0.36).max(0.0);
        let root = if self.name == "snowshoe hare" { 0.07 } else { 0.13 };
        let (blunt, root) = own.unwrap_or((blunt, root));
        // Most are widest below the middle, a mouse's a little above it.
        let widest = if self.name == "spotted hyena" { 1.30 } else if matches!(self.name, "house mouse" | "brown rat") { 1.15 } else { 0.85 };
        // The ears of a coyote and a fox go on down into the fur of the cheek,
        // narrower and narrower, so that no edge is left where they begin.
        let rooted = match self.name {
            "coyote" | "red fox" | "cartoon fox" => 0.34,
            _ => 0.0,
        };
        // One that folds over: where its middle line runs, and how it has turned.
        let fold = self.skin.dog.and_then(|d| d.fold);
        let hung = fold.map(|f| {
            let m = |v: Vec3| vec3(v.x * side, v.y, v.z);
            let (first, last) = (m(f.up).normalize(), m(f.down).normalize());
            let (axis, whole) = Quat::from_rotation_arc(first, last).to_axis_angle();
            let turn = move |u: f32| {
                Quat::from_axis_angle(axis, whole * smooth(f.at - f.soft, f.at + f.soft, u))
            };
            let mut line = vec![b.head];
            for i in 0..60 {
                let way = turn((i as f32 + 0.5) / 60.0) * first;
                line.push(line[i] + way * f.long / 60.0);
            }
            // Which edge is the front one: that one hangs straight.
            let open = lie(m(f.open), first);
            let across = turn(1.0) * first.cross(open);
            (f, first, open, turn, line, across.z.signum())
        });
        let k_size = k;
        // Measured on photographs: a round, shallow bowl that faces the front.
        let hyena = self.name == "spotted hyena";
        let bowl = self.masked().is_some() || hyena;
        let shell = matches!(self.name, "house mouse" | "brown rat" | "brown bear" | "polar bear");
        let place = |v: f32, u: f32, thick: f32| {
            if let Some((f, first, open, turn, line, front)) = &hung {
                let k = (u * 60.0).clamp(0.0, 59.999);
                let i = k as usize;
                let mid = line[i].lerp(line[i + 1], k.fract());
                let (up, open) = (turn(u) * *first, turn(u) * *open);
                let across = up.cross(open);
                // Broad soon after the root, then a triangle with a round tip.
                let t = (u / 0.42).min(1.0);
                let wide = (0.36 + 0.64 * t * (2.0 - t))
                    * (1.0 - smooth(0.36, 1.08, u)).powf(0.85).max(0.0)
                    * (1.0 - u.powi(14)).max(0.0).sqrt();
                let half = f.half * f.long * wide + 0.0008;
                // Rolled at the root, nearly flat where it hangs.
                let first = 0.7 + 1.2 * smooth(0.1, 0.8, f.at);
                let roll = first - (first - 0.45) * smooth(0.0, f.at + f.soft, u);
                let a = v * roll;
                let r = half / roll.min(1.57).sin();
                let round = -open * a.cos() + across * a.sin();
                let fore = across * *front * (f.half * f.long - half) * 0.62 * smooth(0.40, 0.80, u);
                let mut p = mid + fore + open * r * roll.min(1.2).cos() + round * (r + thick);
                // It lies on the cheek and the neck, never in them.
                let clear = 0.0050 * k_size + thick;
                let free = smooth(0.06, 0.30, u);
                for _ in 0..5 {
                    let gap = field(&self.flesh, p) - clear;
                    if gap < 0.0 {
                        p.x -= side * gap * free;
                    }
                }
                return p;
            }
            if hyena {
                // Its outline as it was traced; it leans back at the top, so
                // that light falls into it.
                let s = u;
                let [outer, inner] = hyena_rim(s);
                let own = 0.014 * noise(vec3(v.signum() * 3.0, s * 7.0, side), self.seed + 41) * (s * (1.0 - s) * 6.0).min(1.0);
                let w = 0.5 + 0.5 * v * side;
                let Vec2 { x: high, y: off } = inner.lerp(outer, w);
                let hollow = (-((off + 0.06) / 0.22).powi(2) - ((high - 0.28) / 0.20).powi(2)).exp();
                let off = off + v * side * own;
                let edge = (1.0 - v * v) * (s * (1.0 - s) * 4.0).min(1.0).sqrt();
                let deep = tall * (edge * (0.5 * self.ear[1] * (outer.y - inner.y) + 0.16 * hollow) + 0.20 * high * high);
                let thick = thick * (1.0 - v.powi(6)) * (1.0 - (2.0 * s - 1.0).powi(8));
                return b.head + up * tall * high + across * side * off * tall - open * (deep + thick);
            }
            if bowl {
                let t = 1.0 - (1.0 - u).powf(1.7);
                // They stand broad on the head.
                let foot = 0.92;
                let round = if self.name == "bobcat" {
                    // Drawn out to a point under the tuft.
                    1.0 - ((t - 0.25) / 0.75).max(0.0).powf(1.7)
                } else if self.name == "lynx" {
                    // Upright on the outer side, slanting to the point on the inner.
                    (1.0 - 0.85 * ((t - 0.3) / 0.7).max(0.0).powf(1.35)) * (1.0 - t.powi(12)).max(0.0).sqrt()
                } else if self.name == "house cat" {
                    // A triangle with curved sides and a round tip.
                    (1.0 - ((t - 0.08) / 0.92).max(0.0).powf(2.0)).powf(0.85)

                } else {
                    (1.0 - ((t - 0.5) / 0.5).max(0.0).powi(2)).max(0.0).sqrt()
                };
                let half = self.ear[0] * tall * round * (foot + (1.0 - foot) * smooth(0.0, 0.5, t));
                // A big cat's is a deep cup, on a cushion of muscle and fur that
                // its back grows out of. The skin of the head goes over into it.
                let big = !matches!(self.name, "bobcat" | "lynx" | "house cat");
                let foot = if big { smooth(0.42, 0.0, t) } else { 0.0 };
                let cup = if big { 1.45 } else { 1.0 };
                let deep = cup * self.ear[1] * half * (1.0 - v * v) * (1.0 - 0.75 * t * t);
                let thick = thick * (1.0 + 1.2 * foot) + if thick > 0.0 { 0.17 * tall * foot * smooth(0.0, 0.16, t) * (1.0 - v.powi(4)) } else { 0.0 };
                // Below, its inner edge comes round to the front as well.
                let inside = if big { 0.34 * half * smooth(0.45, 1.0, -v * side) * smooth(0.40, 0.0, t) } else { 0.0 };
                // The outer edge comes in to a notch at the bottom.
                let narrow = if self.name.ends_with("tiger") {
                    // A tiger's turns in sharply below the middle, and under the
                    // notch a small pocket of skin stands on the stalk.
                    let pocket = (-((t - 0.20) / 0.09).powi(2)).exp();
                    1.0 - smooth(0.0, 0.8, v * side) * (0.74 * smooth(0.70, 0.34, t) + 0.14 * smooth(0.12, 0.0, t) - 0.12 * pocket)
                } else if big {
                    1.0 - 0.88 * smooth(0.0, 0.8, v * side) * smooth(0.66, 0.02, t)
                } else {
                    1.0
                };
                // The inner one slants down into the hair of the crown.
                let narrow = if big { narrow + 0.42 * smooth(0.0, 0.9, -v * side) * smooth(0.90, 0.35, t) } else { narrow };
                // It turns in where it meets the head.
                let turned = if big { 0.12 } else { 0.62 } * half * smooth(0.35, 1.0, v * side) * smooth(0.34, 0.0, t).powf(1.4);
                // The foot of a big one runs into the side of the head.
                let sunk = if big { side * 0.26 * tall * smooth(0.42, 0.0, t) } else { 0.0 };
                return b.head
                    + up * tall * t
                    - Vec3::X * sunk
                    + across * (v * half * narrow - side * (turned - 0.5 * inside))
                    + open * (turned + inside - deep - thick);
            }
            if shell {
                // A round shell on a narrow foot. Its rim is rolled in at the
                // foot, and folds of gristle stand round the hole inside.
                let t = u - sunk * (1.0 - u);
                let high = 0.54;
                let round = if t > high {
                    (1.0 - ((t - high) / (1.0 - high)).powi(2)).max(0.0).sqrt()
                } else {
                    (1.0 - (0.80 * (1.0 - t / high)).powi(2)).max(0.0).sqrt()
                };
                let half = self.ear[0] * tall * round + 0.0008 * k;
                let low = smooth(0.55, 0.0, t);
                let deep = self.ear[1] * self.ear[0] * tall * (1.0 - v * v) * (0.55 + 0.85 * low) * round;
                let rolled = smooth(0.70, 1.0, v.abs()) * (0.10 + 0.42 * low) * half;
                let fold = if thick == 0.0 {
                    let about = (v * 0.9).hypot((t - 0.30) * 2.1);
                    let ring = (-((about - 0.52) / 0.10).powi(2)).exp() * smooth(0.95, 0.75, about);
                    let spine = (-((v * side - 0.12) / 0.13).powi(2)).exp() * smooth(0.02, 0.12, t) * smooth(0.42, 0.26, t);
                    let ripple = (t * 46.0 + 2.5 * v * v).sin() * smooth(0.50, 0.66, t) * smooth(0.95, 0.80, t) * smooth(0.8, 0.4, v.abs());
                    self.ear[0] * tall * (0.15 * ring + 0.22 * spine + if self.name == "brown rat" { 0.005 } else { 0.018 } * ripple)
                } else {
                    0.0
                };
                return b.head + up * tall * t + across * (v * half - v.signum() * rolled * 0.75) + open * (rolled + fold - deep - thick);
            }
            let below = (rooted - u * (1.0 + rooted)).max(0.0);
            let u = (u * (1.0 + rooted) - rooted).max(0.0);
            let leaf = (std::f32::consts::PI * (root + (1.0 - root) * u.powf(widest)))
                .sin()
                .max(0.0)
                .powf(blunt);
            // A pig's is no leaf: a round lobe at the tip, a shoulder in front,
            // and behind it a broad flap, as on a photograph.
            let leaf = if self.name == "pig" { lobe(u, smooth(-0.35, 0.35, v * side)) } else { leaf };
            let r = self.ear[0] * tall * leaf + 0.0012 * k;
            let over = ((u - shut) / (1.0 - shut)).max(0.0);
            // A pig's stands open down to its root.
            let round = if self.name == "pig" { 1.85 } else { self.ear[1] };
            let a = v * (round + (1.15 - round) * over);
            let mut bend = open * (-0.012 * k * u * u);
            if self.name == "spotted hyena" {
                // An open dish, not a hood: its tip leans back.
                bend -= open * 0.42 * self.ear[0] * tall * smooth(0.35, 1.0, u);
            }
            let mut r = r * (1.0 - 5.0 * below * below);
            if self.name == "pig" {
                // Its rim rolls back, low on the outside most, the tip nods
                // forward, and ridges run up the inside.
                let edge = smooth(0.62, 1.0, v.abs());
                let low = smooth(0.12, 0.34, u) * smooth(1.0, 0.62, u);
                bend += -open * edge * low * 0.13 * tall
                    + across * v.signum() * edge * low * 0.07 * tall
                    + open * 0.05 * tall * smooth(0.55, 1.0, u).powi(2);
                // The outer half hangs a little.
                let hang = smooth(0.0, 0.40, u) * smooth(1.0, 0.30, u);
                // The stalk goes down into the head.
                bend -= up * 0.06 * tall * smooth(0.18, 0.0, u) + open * 0.05 * tall * smooth(0.24, 0.0, u);
                // Round at its lowest: the very edge hangs no lower than the lobe.
                let far = (v * side).max(0.0);
                bend -= up * 0.33 * tall * hang * far * (2.0 - far);
                let ridge = (v * 7.5 + 1.2 * u).cos() * smooth(0.85, 0.50, v.abs());
                r *= 1.0 + 0.075 * ridge * smooth(0.04, 0.22, u) * smooth(0.85, 0.45, u);
            }
            let round = -open * a.cos() + across * a.sin();
            b.head + up * tall * (u - sunk - below) + bend + open * r * 0.6 + round * (r + thick * leaf)
        };
        if self.name == "pig" {
            // The head makes room for the cup: skin that would stand in it goes
            // back behind its wall.
            let skin = body.under.len();
            for v in &mut body.vertices[..skin] {
                let d = v.pos - b.head;
                let (u, out) = (d.dot(up) / tall + sunk, d.dot(open));
                if !(0.0..0.8).contains(&u) || out.abs() > 0.07 * k {
                    continue;
                }
                let side = d.dot(across);
                // Wall at the nearest place across.
                let wall = (-12..=12)
                    .map(|i| place(i as f32 / 12.0, u, 0.0) - b.head)
                    .min_by(|p, q| (p.dot(across) - side).abs().total_cmp(&(q.dot(across) - side).abs()));
                let Some(wall) = wall.filter(|w| (w.dot(across) - side).abs() < 0.006 * k) else {
                    continue;
                };
                let deep = out - wall.dot(open) + 0.009 * k;
                if deep > 0.0 {
                    let with = smooth(0.0, 0.08, u);
                    v.pos -= open * deep * with;
                    v.hair = 0.0;
                    // The floor of the cup is as pink as its walls.
                    v.colour = v.colour.lerp(self.skin.ear(0.7, 0.30, true).colour, 0.85 * smooth(-0.02, 0.10, u));
                    // It turns with the ear, or it would come through again.
                    if with > 0.5 || usize::from(v.bones[0]) == bone::HEAD {
                        v.bones = [id as u8, bone::HEAD as u8, 0, 0];
                        v.weights = [with, 1.0 - with, 0.0, 0.0];
                    }
                }
            }
        }
        for inside in [false, true] {
            let thick = if inside { 0.0 } else { 0.0022 * k };
            let (nx, ny) = ((22.0 * fine) as usize + 4, (30.0 * fine) as usize + 4);
            Self::sheet(body, nx, ny, !inside, |s, u| {
                let v = s * 2.0 - 1.0;
                let e = 0.01;
                let pos = place(v, u, thick);
                let low = if bowl { u.min(0.985) } else { u };
                let du = place(v, (low + e).min(1.0), thick) - place(v, (low - e).max(0.0), thick);
                let dv = place(v + e, low, thick) - place(v - e, low, thick);
                let n = du.cross(dv).normalize_or(-open) * if inside { -1.0 } else { 1.0 };
                let u = u * (1.0 + rooted) - rooted;
                let spot = self.skin.ear(-v * side, u, inside);
                Vertex {
                    pos,
                    normal: n,
                    colour: spot.colour * (1.0 + 0.2 * noise(pos * 60.0 / k, self.seed)),
                    rough: spot.rough,
                    hair: spot.hair,
                    grain: {
                        // Long hair closes over the opening from both edges;
                        // a cat's grows at the inner one and lies across it.
                        let over = if spot.hair > 0.02 * k { 2.2 } else { 1.0 };
                        let up = match &hung {
                            Some((_, first, _, turn, ..)) => turn(u) * *first,
                            None => up,
                        };
                        let way = if !inside {
                            up
                        } else if bowl {
                            // They fan out from the root, no two tufts alike.
                            let own = noise(vec3(v * 3.0, u * 7.0, side), self.seed + 31);
                            up * (0.55 + 0.9 * u + 1.1 * own) + across * side * (0.45 - 0.65 * v * side)
                        } else {
                            up - across * v * over
                        };
                        lie(way, n)
                    },
                    loose: 0.0,
                    bones: [id as u8, bone::HEAD as u8, 0, 0],
                    weights: if hyena && u < 0.02 {
                        // Its lowest edge hangs beside the cheek, not on it.
                        [0.5 + u * 25.0, 0.5 - u * 25.0, 0.0, 0.0]
                    } else if u < 0.1 && !hyena {
                        [(0.5 + u * 5.0).max(0.0), (0.5 - u * 5.0).min(1.0), 0.0, 0.0]
                    } else {
                        [1.0, 0.0, 0.0, 0.0]
                    },
                }
            });
        }
    }

    /// A flat, tapering strand that falls and lies on whatever is under it.
    fn lock(&self, body: &mut Body, lock: &Lock, id: u64, fine: f32) {
        let steps = (12.0 * fine) as usize + 5;
        let reach = lock.long / steps as f32;
        let (mut p, mut way) = (lock.root, lock.way.normalize_or(Vec3::NEG_Y));
        let own = |k: u64| dice(self.seed + 7, id * 8 + k) - 0.5;
        let stiff = self.name == "zebra" && lock.bone != bone::TAIL;
        // The wool on a bison's head is soft: it curls more than it hangs.
        let soft = self.name == "bison" && lock.bone == bone::HEAD && lock.long < 0.15;
        // A hyena's mane stands half up and leans back.
        let half_up = self.name == "spotted hyena" && lock.bone != bone::TAIL;
        // A giraffe's stands too, and so do the tufts on its horns.
        let brush = self.name == "giraffe" && lock.bone != bone::TAIL;
        let mut path = vec![(p, Vec3::Y)];
        for i in 0..steps {
            let curl = vec3(own(1), 0.0, own(2)) * 0.35 * (i as f32 * 1.7 + own(3) * 9.0).sin();
            // A zebra's mane stands, but for a little nod at the ends.
            let fall = if stiff || brush { 0.02 } else if half_up { 0.09 } else if soft { 0.13 } else { 0.42 };
            way = (way + Vec3::NEG_Y * fall + curl * if stiff || brush { 0.10 } else if soft { 1.6 } else { 0.35 }).normalize();
            p += way * reach;
            let gap = field(&self.flesh, p) - 0.006 * (1.0 + own(4));
            let out = slope(&self.flesh, p).normalize_or(Vec3::Y);
            if gap < 0.0 && lock.bone != bone::TAIL && !stiff && !brush {
                p -= out * gap;
                way = lie(way, out);
            }
            path.push((p, out));
        }
        let tail = lock.bone == bone::TAIL;
        let look = &match &self.skin.stock {
            Some(coat) => self.skin.stock_lock(coat, tail, id),
            None if self.skin.wild == Some(crate::wild_coat::Wild::Hyena) => self.skin.hyena_lock(tail, id),
            None => self.skin.lock(id),
        };
        let root = self.dress(lock.root, Vec3::Y);
        Self::sheet(body, 2, steps, false, |u, v| {
            let i = (v * steps as f32).round() as usize;
            let (c, out) = path[i];
            let along = (path[(i + 1).min(steps)].0 - path[i.saturating_sub(1)].0)
                .normalize_or(Vec3::NEG_Y);
            let turned = Quat::from_axis_angle(along, own(5) * if tail { 6.0 } else { 0.7 });
            let out = turned * lie(out, along);
            let half = lock.wide * 0.5 * (1.0 - 0.93 * v * v) * (u * 2.0 - 1.0);
            Vertex {
                pos: c + along.cross(out) * half,
                normal: (out + along.cross(out) * (u - 0.5)).normalize_or(Vec3::Y),
                // It goes on with the stripes of the neck, dark at the ends.
                colour: if stiff {
                    root.colour.lerp(look.colour, smooth(0.50, 0.85, v))
                } else {
                    look.colour
                },
                rough: look.rough,
                hair: look.hair,
                grain: along,
                loose: v * (lock.long / (0.55 * self.hip)).min(1.0),
                bones: if tail {
                    [bone::TAIL as u8, 0, 0, 0]
                } else {
                    root.bones
                },
                weights: if tail {
                    [1.0, 0.0, 0.0, 0.0]
                } else {
                    root.weights
                },
            }
        });
    }

    fn antler(&self, body: &mut Body, path: &[(Vec3, f32)], fine: f32) {
        let last = path.len() - 1;
        let way = |i: usize| {
            (path[(i + 1).min(last)].0 - path[i.saturating_sub(1)].0).normalize_or(Vec3::Y)
        };
        // One frame carried along the branch, so that it does not twist.
        let mut frames = Vec::new();
        let mut side = way(0).any_orthonormal_vector();
        for i in 0..=last {
            let w = way(i);
            side = Quat::from_rotation_arc(if i == 0 { w } else { way(i - 1) }, w) * side;
            side = lie(side, w);
            frames.push((side, w.cross(side)));
        }
        if matches!(self.name, "bull elk" | "red stag") {
            return self.grooved(body, path, &frames, fine);
        }
        let ringed = self.skin.ringed();
        let boss = self.name == "buffalo" && fine > 0.5;
        // Its cracks are finer than the skin needs to be.
        let fine = if boss { 1.0 } else { fine };
        let bark = self.skin.gnarled() > 0.0 && fine > 0.6;
        let rings = if ringed > 0.0 {
            (ringed * 24.0 * fine) as usize
        } else if bark {
            last * 42
        } else {
            last.max(8) * if boss { 32 } else if self.skin.stock.is_some() && fine > 0.6 { 6 } else { 2 }
        };
        let round = if bark { 120.0 } else if boss { 200.0 } else if self.skin.stock.is_some() { 30.0 } else { 12.0 };
        let at = |u: f32, v: f32| {
            let f = v * last as f32;
            let i = (f as usize).min(last - 1);
            let t = f - i as f32;
            let c = path[i].0.lerp(path[i + 1].0, t);
            let r = path[i].1 + (path[i + 1].1 - path[i].1) * t;
            let a = u * std::f32::consts::TAU;
            let d = frames[i].0.lerp(frames[i + 1].0, t) * a.cos()
                + frames[i].1.lerp(frames[i + 1].1, t) * a.sin();
            (c, d, r)
        };
        Self::sheet(body, (round * fine) as usize + 5, rings, false, |u, v| {
            let (c, d, r) = at(u, v);
            if self.skin.stock.is_some() {
                let mut horn = self.horn_at(c, d, r, v);
                if self.skin.gnarled() > 0.0 {
                    // Scaled and split like old bark round the root, scratched
                    // along the rest: so the light has to see it too.
                    let old = 0.16 + 0.84 * smooth(0.52, 0.16, v);
                    let high = |p: Vec3| {
                        let bend = p + 0.006 * noise(p * 55.0, self.seed + 60);
                        let plate = noise(bend * vec3(62.0, 105.0, 105.0), self.seed + 61);
                        let split = 1.0 - smooth(0.0, 0.16, plate.abs());
                        let grain = noise(p * vec3(150.0, 330.0, 330.0), self.seed + 62);
                        let pit = noise(p * 480.0, self.seed + 63);
                        old * (0.0011 * plate - 0.0015 * split + 0.0007 * grain + 0.0003 * pit)
                    };
                    let p = c + d * r;
                    let h = high(p);
                    let e = 0.0009;
                    let slope = vec3(high(p + Vec3::X * e), high(p + Vec3::Y * e), high(p + Vec3::Z * e)) - h;
                    let slope = slope / e;
                    horn.pos += d * h;
                    horn.normal = (d - (slope - d * slope.dot(d))).normalize_or(d);
                    horn.colour *= (1.0 + 330.0 * h).clamp(0.35, 1.7);
                }
                if ringed > 0.0 {
                    // Rings like a stack of cups, with thin sharp rims, steep above, closer
                    // together near the root, up to the smooth tip.
                    let on = smooth(0.80, 0.66, v) * smooth(0.0, 0.02, v);
                    let own = 0.24 * noise(vec3(v * 31.0, 3.0, 0.0), self.seed + 57) + 0.10 * noise(d * 2.2 + vec3(0.0, v * 40.0, 0.0), self.seed + 58);
                    let turn = (ringed * v * (1.35 - 0.43 * v) + own + 0.05 * (u * std::f32::consts::TAU).cos()).fract();
                    let up = (0.25 * smooth(0.10, 0.60, turn) + 0.75 * smooth(0.56, 0.86, turn)) * smooth(1.0, 0.92, turn);
                    let slope = if turn < 0.56 { -0.10 } else if turn < 0.86 { -0.60 } else if turn > 0.92 { 1.3 } else { 0.0 };
                    horn.pos = c + d * r * (0.935 + 0.125 * up * on) * if v > 0.999 { 0.05 } else { 1.0 };
                    horn.normal = (d + way(((v * last as f32) as usize).min(last - 1)) * slope * on).normalize_or(Vec3::Y);
                    let under = smooth(0.90, 0.97, turn).max(smooth(0.14, 0.0, turn));
                    horn.colour *= 1.0 + on * (0.22 * up - 0.08 - 0.50 * under);
                }
                if boss {
                    // The furrows catch the light.
                    let near = |u: f32, v: f32| {
                        let (c, d, r) = at(u, v);
                        self.horn_at(c, d, r, v).pos
                    };
                    let (du, dv) = (0.004, 0.0025);
                    let across = near(u + du, v) - near(u - du, v);
                    let along = near(u, (v + dv).min(0.998)) - near(u, (v - dv).max(0.0));
                    let n = across.cross(along).normalize_or(d);
                    horn.normal = if n.dot(d) < 0.0 { -n } else { n };
                }
                return horn;
            }
            // Beaded and grooved, worn smooth and pale at the tips.
            let old = 1.0 - (0.0055 / r.max(0.001)).min(1.0);
            let bump = noise(c * 160.0 + d * 2.0, self.seed) * old;
            Vertex {
                pos: c + d * r * (1.0 + 0.16 * bump) * if v > 0.999 { 0.05 } else { 1.0 },
                normal: d.normalize_or(Vec3::Y),
                colour: vec3(0.50, 0.41, 0.29).lerp(
                    vec3(0.15, 0.090, 0.050),
                    (old * 1.6 + 0.35 * bump).clamp(0.0, 1.0),
                ),
                rough: 0.55,
                hair: 0.0,
                grain: Vec3::Y,
                loose: 0.0,
                bones: [bone::HEAD as u8, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            }
        });
    }
}

/// How broad a pig's ear is at `u` of its height, against its middle: the
/// front edge, going over into the outer one.
fn lobe(u: f32, outer: f32) -> f32 {
    let at = |t: &[[f32; 2]]| {
        let i = t.partition_point(|p| p[0] <= u).clamp(1, t.len() - 1);
        let ([a, p], [b, q]) = (t[i - 1], t[i]);
        p + (q - p) * smooth(a, b, u)
    };
    let front = at(&[[0.0, 0.80], [0.24, 0.92], [0.50, 1.02], [0.62, 0.98], [0.78, 0.56], [1.0, 0.40]]);
    let back = at(&[[0.0, 0.82], [0.20, 1.04], [0.42, 1.20], [0.60, 0.90], [0.82, 0.48], [1.0, 0.36]]);
    let tip = ((u - 0.86) / 0.14).clamp(0.0, 1.0);
    (front + (back - front) * outer) * (1.0 - tip * tip).sqrt()
}

impl Plan {
    /// A spot on a horn: rings of growth near its root, smooth at the tip.
    fn horn_at(&self, c: Vec3, d: Vec3, r: f32, v: f32) -> Vertex {
        let old = smooth(0.62, 0.05, v);
        let k = 1.0 / self.skin.size;
        let ring = noise(vec3(v * 46.0, 0.0, 0.0) + d * 0.35, self.seed + 51)
            * (1.0 - 0.75 * smooth(0.036, 0.056, r / self.skin.size));
        let fine = noise((c + d * r) * k * 300.0, self.seed + 52);
        // A boss is furrowed and pitted like bark.
        let boss = smooth(0.042, 0.060, r * k).max(self.skin.gnarled() * smooth(0.45, 0.12, v));
        let on = (c + d * r) * k;
        // Its furrows run outwards, bent and broken.
        let bent = 0.45 * noise(on * vec3(12.0, 26.0, 26.0), self.seed + 53);
        let furrow = |at: Vec3, seed: u64| 1.0 - smooth(0.0, 0.30, noise(at + bent, self.seed + seed).abs());
        // Worn smooth on top of the head, rough where it narrows to the horn.
        let worn = smooth(0.17, 0.07, on.x.abs());
        let bark = 0.22 * noise(on * 24.0, self.seed + 55)
            - (0.70 - 0.15 * worn) * furrow(on * vec3(24.0 - 12.0 * worn, 84.0, 84.0), 53)
            - (0.22 - 0.06 * worn) * furrow(on * vec3(52.0 - 30.0 * worn, 190.0, 190.0), 54);
        let [root, middle, tip] = self.skin.horn();
        let [from, to] = self.skin.horn_turns();
        let colour = root
            .lerp(middle, smooth(from, to, v + 0.06 * ring * from))
            .lerp(tip, smooth(0.66, 0.90, v + 0.05 * ring));
        Vertex {
            pos: c + d * r * (1.0 + 0.045 * ring * old + (0.062 - 0.030 * worn) * bark * boss) * if v > 0.999 { 0.05 } else { 1.0 },
            normal: d.normalize_or(Vec3::Y),
            colour: colour * (1.0 + (0.20 * ring + 0.12 * fine) * (0.35 + 0.65 * old) + ((0.50 + 0.45 * worn) * bark + 0.18) * boss),
            rough: 0.36 + 0.25 * old * smooth(to + 0.1, from, v) + 0.08 * boss,
            hair: 0.0,
            grain: Vec3::Y,
            loose: 0.0,
            bones: [bone::HEAD as u8, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// One branch of a big antler: furrows where the blood once ran, beads
    /// between them that are thickest at the burr, ivory tips.
    fn grooved(
        &self,
        body: &mut Body,
        path: &[(Vec3, f32)],
        frames: &[(Vec3, Vec3)],
        fine: f32,
    ) {
        let last = path.len() - 1;
        let long: f32 = path.windows(2).map(|p| p[0].0.distance(p[1].0)).sum();
        let at = |u: f32, v: f32| {
            let f = v.clamp(0.0, 1.0) * last as f32;
            let i = (f as usize).min(last - 1);
            let t = f - i as f32;
            let c = path[i].0.lerp(path[i + 1].0, t);
            let r = path[i].1 + (path[i + 1].1 - path[i].1) * t;
            let a = u * std::f32::consts::TAU;
            let d = frames[i].0.lerp(frames[i + 1].0, t) * a.cos()
                + frames[i].1.lerp(frames[i + 1].1, t) * a.sin();
            let old = 1.0 - (0.0065 / r.max(0.001)).min(1.0);
            let along = v * long;
            // They run along it, however it bends.
            let round = vec3(a.cos(), a.sin(), 0.0);
            let turn = d * 2.6;
            let furrow = noise(round * 3.4 + Vec3::Z * along * 3.0 + path[0].0 * 9.0, self.seed);
            let furrow = 1.0 - smooth(0.0, 0.24, furrow.abs());
            // Finer ones between them, and pearls round the burr.
            let thin = noise(round * 8.0 + Vec3::Z * along * 5.0 + path[0].0 * 5.0, self.seed + 9);
            let furrow = furrow.max(0.75 * (1.0 - smooth(0.0, 0.26, thin.abs())));
            let bead = noise(turn * 3.2 + Vec3::Y * along * 95.0, self.seed + 5);
            let lift = old * (0.0016 * bead.max(0.0) - 0.0030 * furrow + 0.0062 * bead * smooth(0.036, 0.042, r)) * smooth(0.0, 0.02, r);
            let end = if v > 0.999 { 0.05 } else { 1.0 };
            (c + d * (r * end + lift), d, old, furrow, bead)
        };
        let around = (30.0 * fine) as usize + 5;
        let rings = ((long * 260.0 * fine) as usize).max(last * 2);
        Self::sheet(body, around, rings, false, |u, v| {
            let (pos, d, old, furrow, bead) = at(u, v);
            let (du, dv) = (0.5 / around as f32, 0.5 / rings as f32);
            let across = at(u + du, v).0 - at(u - du, v).0;
            let along = at(u, (v + dv).min(0.998)).0 - at(u, (v - dv).max(0.0)).0;
            let n = across.cross(along).normalize_or(d);
            let n = if n.dot(d) < 0.0 { -n } else { n };
            // A red stag's are brown out to the points, and only these are rubbed pale.
            let stag = self.name == "red stag";
            let bark = if stag { vec3(0.150, 0.100, 0.068) } else { vec3(0.128, 0.098, 0.076) } * (1.0 + 0.30 * bead - 0.74 * furrow);
            // Rubbed on trees: ivory towards every point.
            let old = if stag { 0.53 * (1.0 - 0.95 * smooth(0.085, 0.015, pos.distance(path[last].0) / self.skin.size)) } else { old * (1.0 - 0.85 * smooth(0.45, 0.88, v)) };
            Vertex {
                pos,
                normal: n,
                colour: vec3(0.56, 0.46, 0.33).lerp(bark, (old * 1.9).clamp(0.0, 1.0)),
                rough: 0.50 + 0.15 * old,
                hair: 0.0,
                grain: Vec3::Y,
                loose: 0.0,
                bones: [bone::HEAD as u8, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            }
        });
    }
}

/// The way each vertex of the skin faces, from the triangles round it.
pub(crate) fn facing(at: &[Vec3], faces: &[u32]) -> Vec<Vec3> {
    let mut sum = vec![Vec3::ZERO; at.len()];
    for t in faces.chunks(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| i as usize);
        if a.max(b).max(c) >= at.len() {
            continue;
        }
        let n = (at[b] - at[a]).cross(at[c] - at[a]);
        for i in [a, b, c] {
            sum[i] += n;
        }
    }
    for n in &mut sum {
        *n = n.normalize_or_zero();
    }
    sum
}

/// Move skin along its normals, and turn the normals by as much as it turned.
fn swell(at: &mut [Vec3], normals: &mut [Vec3], by: &[f32], faces: &[u32]) {
    let flat = facing(at, faces);
    for ((p, n), by) in at.iter_mut().zip(normals.iter()).zip(by) {
        *p += *n * by;
    }
    for ((n, was), is) in normals.iter_mut().zip(flat).zip(facing(at, faces)) {
        *n = (*n + is - was).normalize_or(*n);
    }
}

impl Body {
    /// Raise the skin at rest.
    pub(crate) fn raise(&mut self, by: &[f32]) {
        let mut at: Vec<Vec3> = self.vertices.iter().map(|v| v.pos).collect();
        let mut normals: Vec<Vec3> = self.vertices.iter().map(|v| v.normal).collect();
        swell(&mut at, &mut normals, by, &self.indices);
        for ((v, p), n) in self.vertices.iter_mut().zip(at).zip(normals) {
            (v.pos, v.normal) = (p, n);
        }
    }

    /// Only the skin where `inside` says so, without hair or eyes. It moves as the whole does.
    pub(crate) fn part(&self, inside: impl Fn(Vec3) -> bool) -> Self {
        let skin = self.locks.iter().map(|l| l.start as usize).min().unwrap_or(self.vertices.len());
        let mut new = vec![u32::MAX; skin];
        let mut part = Self {
            rest: self.rest.clone(),
            muscles: self.muscles.clone(),
            folds: self.folds.as_ref().map(|f| Folds { by: f.by, high: Vec::new() }),
            ..Self::default()
        };
        for t in self.indices.chunks(3) {
            if t.iter().any(|&i| i as usize >= skin || !inside(self.vertices[i as usize].pos)) {
                continue;
            }
            for &i in t {
                let i = i as usize;
                if new[i] == u32::MAX {
                    new[i] = part.vertices.len() as u32;
                    part.vertices.push(self.vertices[i]);
                    part.under.extend(self.under.get(i).copied());
                    if let (Some(to), Some(from)) = (&mut part.folds, &self.folds) {
                        to.high.push(from.high.get(i).copied().unwrap_or(0.0));
                    }
                }
                part.indices.push(new[i]);
            }
        }
        part
    }

    /// The same animal, bigger or smaller, as [`Plan::scale`] does it.
    pub fn scale(&mut self, k: f32) {
        for v in &mut self.vertices {
            v.pos *= k;
            v.hair *= k;
        }
        for p in &mut self.rest {
            *p *= k;
        }
        for m in &mut self.muscles {
            m.scale(k);
        }
        for c in self.under.iter_mut().flatten() {
            c.1 *= k;
        }
        if let Some(folds) = &mut self.folds {
            folds.high.iter_mut().for_each(|f| *f *= k);
            if let Drawn::Lips(lips) = &mut folds.by {
                lips.iter_mut().for_each(|l| l.1 *= k);
            }
        }
        for e in &mut self.eyes {
            e.at *= k;
            e.radius *= k;
        }
    }

    /// Where a vertex goes with its bones, before the muscles move it.
    fn hung(&self, v: &Vertex, pose: &Pose) -> (Vec3, Vec3, Vec3) {
        let (mut p, mut n, mut g) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        for (&b, w) in v.bones.iter().zip(v.weights) {
            if w > 0.0 {
                let (turn, start) = pose.joints[b as usize];
                p += (start + turn * (v.pos - self.rest[b as usize])) * w;
                n += turn * v.normal * w;
                g += turn * v.grain * w;
            }
        }
        p += pose.stream * v.loose * v.loose;
        (p, n.normalize_or(Vec3::Y), g.normalize_or(Vec3::NEG_Y))
    }

    /// Every vertex in this pose, with the muscles at work under the skin:
    /// where it is, which way it faces, and which way its hair lies.
    pub fn posed(&self, pose: &Pose) -> Vec<(Vec3, Vec3, Vec3)> {
        let mut all: Vec<_> = self.vertices.iter().map(|v| self.hung(v, pose)).collect();
        if self.under.is_empty() {
            return all;
        }
        let states: Vec<_> = self
            .muscles
            .iter()
            .map(|m| m.state(&self.rest, pose))
            .collect();
        let mut by: Vec<f32> = self.under.iter().map(|c| bulge(c, &states)).collect();
        if let Some(folds) = &self.folds {
            let (turn, start) = pose.joints[bone::HEAD];
            let [left, right] = match folds.by {
                Drawn::Jaw(jaw) => [crate::jaws::wide(turn.angle_between(pose.joints[jaw].0)); 2],
                Drawn::Lips(lips) => lips.map(|(id, goes)| (pose.joints[id].1 - start - turn * (self.rest[id] - self.rest[bone::HEAD])).length() / goes),
            };
            // Over the bridge of the nose both sides meet.
            let near = 0.25 * self.rest[bone::HEAD].distance(self.rest.get(bone::HEAD + 1).copied().unwrap_or_default()).max(1e-3);
            for ((b, f), v) in by.iter_mut().zip(&folds.high).zip(&self.vertices) {
                let t = (0.5 + 0.5 * v.pos.x / near).clamp(0.0, 1.0);
                *b += f * (right + (left - right) * t);
            }
        }
        let was: Vec<Vec3> = all[..by.len()].iter().map(|v| v.0).collect();
        let mut at = was.clone();
        let mut normals: Vec<Vec3> = all[..by.len()].iter().map(|v| v.1).collect();
        swell(&mut at, &mut normals, &by, &self.indices);
        for ((v, p), n) in all.iter_mut().zip(at).zip(normals) {
            (v.0, v.1) = (p, n);
        }
        self.carry(&was, &mut all);
        all
    }

    /// Takes every lock along, whole, with the skin it grows on, which was at
    /// `was` before.
    pub(crate) fn carry(&self, was: &[Vec3], all: &mut [(Vec3, Vec3, Vec3)]) {
        let firsts = self.locks.iter().flat_map(|l| l.clone().step_by(7));
        for (first, (t, w)) in firsts.zip(&self.roots) {
            let by: Vec3 = t.iter().zip(w).filter_map(|(&i, w)| Some((all[i as usize].0 - *was.get(i as usize)?) * *w)).sum();
            for v in &mut all[first as usize..first as usize + 7] {
                v.0 += by;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Leaving out what is far off changes nothing, on whatever animal.
    #[test]
    fn what_is_far_off_does_not_count() {
        let cat = |b: &crate::breed::Dials| Plan::house_cat(b, 11);
        let all = [Plan::deer(3), Plan::squirrel(3), Plan::fox(4), Plan::hare(7, 0.0), cat(&(&crate::house::SHORTHAIR).into())];
        let (mut asked, mut left) = (0, 0);
        for mut plan in all {
            plan.scale(1.0 / plan.skin.size);
            let flesh = &plan.flesh;
            for i in 0..400_usize {
                let f = &flesh[i * 7 % flesh.len()];
                let middle = f.a.lerp(f.b, (i % 5) as f32 * 0.25) + Vec3::X * f.ra * (i % 3) as f32 * 0.5;
                let wide = 0.03 + 0.02 * (i % 4) as f32;
                let near = Around::new(flesh, middle, wide, 0.01 * (i % 5) as f32);
                let closer = near.closer(middle + Vec3::Y * wide * 0.4, wide * 0.5);
                left += flesh.len() - near.near.len();
                asked += flesh.len();
                for k in 0..40 {
                    let (a, b) = (k as f32 * 2.4, 1.0 - k as f32 / 19.5);
                    let round = vec3(a.cos(), a.sin(), 0.0) * (1.0 - b * b).max(0.0).sqrt() + Vec3::Z * b;
                    let p = middle + round * wide * 1.1 * (k % 8) as f32 / 7.0;
                    let whole = field(flesh, p);
                    assert!((near.field(p) - whole).abs() < 1e-6, "{} at {p}", plan.name);
                    assert!((closer.field(p) - whole).abs() < 1e-6, "{} close to {p}", plan.name);
                }
            }
        }
        assert!(left * 2 > asked, "only {left} of {asked} left out");
    }

    /// Whatever the size of the cells, the skin closes over the borders of the
    /// blocks it is measured in.
    #[test]
    fn a_skin_of_any_fineness_closes() {
        let mut squirrel = Plan::squirrel(3);
        squirrel.scale(1.0 / squirrel.skin.size);
        let squirrel = &squirrel;
        std::thread::scope(|all| {
            for i in 0..12 {
                all.spawn(move || {
                    let cell = 0.0018 * (1.0 + 0.10 * i as f32);
                    let net = Net::sample(&squirrel.flesh, &squirrel.hollows, cell);
                    let (points, faces) = net.skin();
                    assert!(
                        faces.iter().all(|&f| (f as usize) < points.len()),
                        "a hole at {cell}"
                    );
                });
            }
        });
    }
}

use super::{FAT, SKIN, SINEW, bones::Piece, grained, nearest, red, soft_min};
use crate::coat::{noise, smooth};
use crate::flesh::{each, field};
use crate::gait::Pose;
use crate::muscle::Muscle;
use crate::plan::{Flesh, Plan};
use std::sync::Arc;
use bevy_math::{IVec3, Quat, Vec2, Vec3, ivec3, vec3};

/// What lies under the skin at any place of a hoofed animal at rest, for teeth that go deep:
/// give it to `foreplay_rive::Meat`.
pub struct Under {
    flesh: Vec<Flesh>,
    /// Each with how far it was moved inwards: see [`Under::sunk`].
    bones: Vec<(Piece, Vec3)>,
    muscles: Vec<Muscle>,
    /// Bones of animals without hooves, as far as they are known: rods in the flesh.
    rods: Vec<(Vec3, Vec3, f32)>,
    room: Arc<Room>,
    size: f32,
    mm: f32,
    /// How high the lower legs begin: there bone does lie right under the skin.
    knees: f32,
    seed: u64,
    lies: Option<Lies>,
}

/// The hollow of the trunk: floor and roof of each slice, and half its width from the floor up.
struct Room {
    ends: [f32; 2],
    slices: Vec<([f32; 2], [f32; Room::HIGH])>,
}

impl Room {
    const LONG: usize = 80;
    const HIGH: usize = 16;

    fn of(plan: &Plan) -> Self {
        let hollow = plan.hollow();
        let ends = [hollow.z(hollow.count().iter().sum::<f32>() + 1.5), hollow.z(0.4)];
        let slices = (0..Self::LONG)
            .map(|i| {
                let z = ends[0] + (ends[1] - ends[0]) * i as f32 / (Self::LONG - 1) as f32;
                (hollow.rise(z), std::array::from_fn(|j| hollow.wall(z, j as f32 / (Self::HIGH - 1) as f32)))
            })
            .collect();
        Self { ends, slices }
    }

    fn within(&self, p: Vec3) -> f32 {
        let ends = (p.z - self.ends[0]).min(self.ends[1] - p.z);
        if ends < -0.05 {
            return ends;
        }
        let f = ((p.z - self.ends[0]) / (self.ends[1] - self.ends[0])).clamp(0.0, 1.0) * (Self::LONG - 1) as f32;
        let i = (f as usize).min(Self::LONG - 2);
        let t = f - i as f32;
        let (a, b) = (&self.slices[i], &self.slices[i + 1]);
        let [low, top] = [0, 1].map(|k| a.0[k] + (b.0[k] - a.0[k]) * t);
        let y = ((p.y - low) / (top - low)).clamp(0.02, 0.98) * (Self::HIGH - 1) as f32;
        let j = (y as usize).min(Self::HIGH - 2);
        let at = |s: &[f32; Self::HIGH]| s[j] + (s[j + 1] - s[j]) * (y - j as f32);
        let wide = at(&a.1) * (1.0 - t) + at(&b.1) * t;
        let k = 0.025;
        soft_min(soft_min(wide - p.x.abs(), p.y - low, k), soft_min(top - p.y, ends, k), k)
    }
}

/// Where places of the lying body were at rest: a grid of how far they are from a stiff turn.
struct Lies {
    low: Vec3,
    n: IVec3,
    /// Back to rest by the thigh or whatever bone holds the middle.
    turn: Quat,
    now: Vec3,
    was: Vec3,
    off: Vec<Vec3>,
}

impl Lies {
    const CELL: f32 = 0.025;

    fn rest(&self, p: Vec3) -> Vec3 {
        let v = ((p - self.low) / Self::CELL).clamp(Vec3::ZERO, (self.n - 2).as_vec3() + 0.999);
        let (i, f) = (v.floor().as_ivec3(), v.fract());
        let mut off = Vec3::ZERO;
        for k in 0..8 {
            let c = ivec3(k & 1, k >> 1 & 1, k >> 2 & 1);
            let w = Vec3::select(c.cmpeq(IVec3::ONE), f, 1.0 - f).element_product();
            let j = i + c;
            off += w * self.off[(j.x + self.n.x * (j.y + self.n.y * j.z)) as usize];
        }
        self.was + self.turn * (p - self.now) + off
    }
}

/// The muscle at a place.
#[derive(Clone, Copy, Debug)]
pub struct Fibre {
    pub name: &'static str,
    pub which: usize,
    /// Which way its fibres run.
    pub along: Vec3,
    /// How clear of the next muscle it is: 0 at the seam.
    pub seam: f32,
}

impl Plan {
    /// Flesh, muscles and bones, to be asked place by place.
    pub fn under(&self) -> Under {
        let size = self.skin.size;
        let mut drawn = self.clone();
        drawn.scale(1.0 / size);
        drawn.skin.size = 1.0;
        let hoofed = self.paws.is_none();
        // As thick as a bone of that length is: a thigh bone is about a twelfth as wide as long.
        let rod = |b: &crate::plan::Bone| (b.head, b.tail, (0.042 * b.head.distance(b.tail)).min(0.016 * drawn.hip));
        let rods = if hoofed { Vec::new() } else { drawn.bones.iter().map(rod).collect() };
        let knees = drawn.legs.iter().map(|l| drawn.bones[l.upper].tail.y).fold(f32::MIN, f32::max);
        let room = Arc::new(Room::of(&drawn));
        let bones = if hoofed { Under::sunk(&drawn, drawn.hoofed_bones()) } else { Vec::new() };
        Under { rods, room, bones, muscles: drawn.muscles(), mm: drawn.hip / 1.24 * 1e-3, knees, seed: drawn.seed, flesh: drawn.flesh, size, lies: None }
    }
}

impl Under {
    /// The bones are a horse's, fitted to the joints. In a slimmer thigh or upper arm they would come
    /// through the skin: there they go inwards until muscle covers the shaft. How much of it is a
    /// guess: 9 parts in 100 of a thigh bone's length, 5 of an upper arm's.
    fn sunk(plan: &Plan, bones: Vec<Piece>) -> Vec<(Piece, Vec3)> {
        each(bones.len(), |i| {
            let b = &bones[i];
            let Some(leg) = plan.legs.iter().find(|l| l.upper == b.on) else { return Vec3::ZERO };
            let own = &plan.bones[b.on];
            let (way, long) = ((own.tail - own.head).normalize_or(Vec3::NEG_Y), own.head.distance(own.tail));
            let step = long / 30.0;
            let n = ((b.high - b.low) / step).ceil().as_ivec3();
            let mut shaft = Vec::new();
            for k in 0..n.x * n.y * n.z {
                let p = b.low + ivec3(k % n.x, k / n.x % n.y, k / n.x / n.y).as_vec3() * step;
                let on = (p - own.head).dot(way) / long;
                if (0.3..0.7).contains(&on) && b.distance(p) < 0.0 {
                    shaft.push(p);
                }
            }
            let least = if leg.front { 0.05 } else { 0.09 } * long;
            let inwards = Vec3::NEG_X * own.head.x.signum();
            let bare = |far: f32| shaft.iter().map(|p| field(&plan.flesh, *p + inwards * far)).fold(f32::MIN, f32::max);
            (0..=20).map(|k| inwards * (0.01 * long * k as f32)).find(|v| bare(v.length()) < -least).unwrap_or(inwards * (0.1 * long))
        })
        .into_iter()
        .zip(bones)
        .map(|(off, b)| (b, off))
        .collect()
    }

    /// The part of it round a place at rest, which answers much quicker.
    pub fn near(&self, middle: Vec3, reach: f32) -> Self {
        let (at, far) = (middle / self.size, reach / self.size);
        Self {
            flesh: self.flesh.iter().filter(|f| f.distance(at) < far + f.soft.abs() + 0.08).copied().collect(),
            bones: self.bones.iter().filter(|(b, off)| b.at_least(at - *off) < far + 0.03).cloned().collect(),
            muscles: self.muscles.iter().filter(|m| m.off(at) < far + 0.12).cloned().collect(),
            rods: self.rods.clone(),
            room: self.room.clone(),
            size: self.size,
            mm: self.mm,
            knees: self.knees,
            seed: self.seed,
            lies: None,
        }
    }

    /// Asks only for places in this box, metres at rest: much quicker.
    pub fn within(mut self, low: Vec3, high: Vec3) -> Self {
        let (low, high) = (low / self.size, high / self.size);
        let (middle, reach) = (0.5 * (low + high), 0.5 * low.distance(high));
        self.flesh.retain(|f| f.distance(middle) < reach + f.soft.abs() + 0.08);
        self.bones.retain(|(b, off)| b.at_least(middle - *off) < reach + 0.03);
        self
    }

    /// From now on places are given as the animal lies in this pose, in the world, round `middle`.
    pub fn lying(mut self, plan: &Plan, pose: &Pose, middle: Vec3, reach: f32) -> Self {
        let rest: Vec<Vec3> = plan.bones.iter().map(|b| b.head).collect();
        let to = |p: Vec3| {
            let (bones, weights) = plan.hung_on(p);
            (0..4).map(|k| (bones[k] as usize, weights[k])).map(|(b, w)| (pose.joints[b].1 + pose.joints[b].0 * (p - rest[b])) * w).sum::<Vec3>()
        };
        // The bone that brings the middle back best.
        let back = |b: usize, p: Vec3| rest[b] + pose.joints[b].0.inverse() * (p - pose.joints[b].1);
        let own = (0..rest.len()).min_by(|&a, &b| to(back(a, middle)).distance(middle).total_cmp(&to(back(b, middle)).distance(middle))).unwrap_or(0);
        let n = IVec3::splat((2.0 * reach / Lies::CELL).ceil() as i32 + 1);
        let low = middle - reach;
        let turn = pose.joints[own].0.inverse();
        let off = each((n.x * n.y * n.z) as usize, |i| {
            let i = i as i32;
            let p = low + ivec3(i % n.x, i / n.x % n.y, i / n.x / n.y).as_vec3() * Lies::CELL;
            let first = back(own, p);
            let mut q = first;
            for _ in 0..8 {
                q -= turn * (to(q) - p) * 0.8;
            }
            if (to(q) - p).length() < 0.01 { q - first } else { Vec3::ZERO }
        });
        self.lies = Some(Lies { low, n, turn, now: pose.joints[own].1, was: rest[own], off });
        let (a, b) = (0..8).map(|k| self.rest(middle + reach * vec3((k & 1) as f32 * 2.0 - 1.0, (k >> 1 & 1) as f32 * 2.0 - 1.0, (k >> 2 & 1) as f32 * 2.0 - 1.0))).fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p), b.max(p)));
        self.within(a, b)
    }

    /// Where a place was at rest.
    pub fn rest(&self, p: Vec3) -> Vec3 {
        self.lies.as_ref().map_or(p, |l| l.rest(p))
    }

    /// How thick the skin is, metres. A guess: 4.5 mm on a horse of 1.24 m at the hip.
    pub fn skin(&self) -> f32 {
        SKIN * self.mm * self.size
    }

    /// Metres from the under side of the skin inwards, below 0 outside.
    pub fn deep(&self, p: Vec3) -> f32 {
        (-field(&self.flesh, self.rest(p) / self.size) - SKIN * self.mm) * self.size
    }

    /// Metres to the nearest bone, below 0 in it.
    pub fn bone(&self, p: Vec3) -> f32 {
        let p = self.rest(p) / self.size;
        let rod = |&(a, b, r): &(Vec3, Vec3, f32)| {
            let t = ((p - a).dot(b - a) / a.distance_squared(b).max(1e-9)).clamp(0.0, 1.0);
            p.distance(a.lerp(b, t)) - r
        };
        let rods = self.rods.iter().map(rod);
        let near = self.bones.iter().filter(|(b, off)| b.at_least(p - *off) < 0.10).map(|(b, off)| b.distance(p - *off)).chain(rods).fold(0.10, f32::min);
        // The same horse's head and neck in a slimmer one: something red always lies over the bone.
        let over = if self.high(p) { 12.0 * self.mm + field(&self.flesh, p) } else { f32::MIN };
        near.max(over) * self.size
    }

    /// Whether a place, in the measure of the bones, is above the knees and hocks.
    fn high(&self, p: Vec3) -> bool {
        p.y > self.knees
    }

    /// Metres inside the hollow of chest and belly, below 0 outside: there lie the guts.
    pub fn hollow(&self, p: Vec3) -> f32 {
        self.room.within(self.rest(p) / self.size) * self.size
    }

    pub fn fibre(&self, p: Vec3) -> Fibre {
        let p = self.rest(p) / self.size;
        if self.muscles.is_empty() {
            return Fibre { name: "flesh", which: 0, along: Vec3::Z, seam: 1.0 };
        }
        let (_, _, seam, which) = nearest(&self.muscles, p);
        let m = &self.muscles[which];
        // Along it, its own measure grows fastest.
        let e = 0.004;
        let far = |p: Vec3| m.fibre(p).0[0];
        let along = Vec3::from([Vec3::X, Vec3::Y, Vec3::Z].map(|a| far(p + a * e) - far(p - a * e)));
        let along = along.normalize_or(m.way());
        Fibre { name: m.name, which, along: self.lies.as_ref().map_or(along, |l| l.turn.inverse() * along), seam }
    }

    /// The colour of the flesh there, how much a bundle of fibres stands out, and where it is
    /// across them. `outside` is 1 on what lay right under the skin.
    pub fn look(&self, p: Vec3, outside: f32) -> (Vec3, f32, Vec2) {
        let deep = self.deep(p) / self.size / self.mm;
        let (p, s) = (self.rest(p) / self.size, self.seed);
        let (at, _, seam, who) = if self.muscles.is_empty() { ([p.z, p.x, p.y], 0.0, 1.0, 0) } else { nearest(&self.muscles, p) };
        let (on, grain) = grained(at, who, s);
        let blot = noise(p * 13.0, s + 80) + 0.5 * noise(p * 41.0, s + 81);
        let fat = 2.4 + 2.2 * smooth(-0.3, 0.6, noise(p * 3.0, s + 82)) + 0.35 * blot;
        // It lies in patches; between them the muscle shows through its own thin sheet.
        let patchy = 0.12 + 0.88 * smooth(-0.12, 0.30, noise(p * 5.0, s + 83) + 0.5 * noise(p * 17.0, s + 84) + 0.2 * blot);
        let is_fat = (smooth(fat + 1.6, fat - 0.8, deep) * patchy).max(0.75 * outside * smooth(0.1, 0.7, blot));
        let sheen = vec3(0.50, 0.30, 0.26).lerp(FAT, smooth(-0.25, 0.45, noise(p * 7.5, s + 88) + 0.4 * blot));
        // The sheet between two muscles is thin, and stays on in streaks where they were torn apart.
        let streak = smooth(0.05, 0.6, noise(vec3(on.x * 90.0, on.y * 90.0, at[0] * 5.0), s + 87));
        let c = red(p, grain, 1.0, s).lerp(SINEW, 0.42 * streak * smooth(0.06, 0.01, seam));
        let c = c.lerp(sheen, 0.88 * is_fat);
        // The thin sheet over a muscle lets the red through.
        (c.lerp(SINEW, 0.22 * outside * (1.0 - is_fat)), grain * (1.0 - is_fat), on)
    }
}

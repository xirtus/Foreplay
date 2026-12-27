use crate::sheet::Free;
use bevy_math::{IVec3, Mat3, Vec3, ivec3};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

/// What a thick piece of flesh is made of.
#[derive(Clone, Copy, Debug)]
pub struct Grain {
    /// Kilograms in a cubic metre.
    pub dense: f32,
    /// Pascals: how stiff it is along its fibres and across them.
    pub along: f32,
    pub across: f32,
    /// How much longer it is when it breaks, along and across.
    pub runs: f32,
    pub splits: f32,
    /// What part of `splits` is enough between two muscles: only loose web is there.
    pub seam: f32,
    /// How far, in metres, it comes off a bone before what holds it there gives way.
    pub bone: f32,
}

impl Grain {
    /// Red muscle. Stiffness and breaking stretch: pig, Takaza and others 2013 (10 kPa along
    /// and 77 kPa across at a stretch of 1.1; broken at 1.65 along and 1.15 across). How much
    /// weaker a seam is and how well it sticks to bone are guesses.
    pub const MUSCLE: Self = Self {
        dense: 1060.0,
        along: 0.10e6,
        across: 0.77e6,
        runs: 0.65,
        splits: 0.15,
        seam: 0.5,
        bone: 0.010,
    };

    /// Scales tear strains (`runs`, `splits`) and bone adhesion distance (`bone`)
    /// by `scale` (clamped to a positive minimum of `0.05`; non-finite values
    /// fall back to `1.0`). Apply **before** [`Meat::fill`] so each link's cached
    /// `most` threshold stays in sync with [`Meat::step`].
    pub fn with_tear_scale(mut self, scale: f32) -> Self {
        let s = if scale.is_finite() {
            scale.max(0.05)
        } else {
            1.0
        };
        self.runs *= s;
        self.splits *= s;
        self.bone *= s;
        self
    }
}

/// One place of the flesh at rest.
#[derive(Clone, Copy, Debug)]
pub struct Bit {
    pub at: Vec3,
    /// Which way its fibres run.
    pub fibre: Vec3,
    /// Which muscle it belongs to.
    pub muscle: u32,
    /// How far it is from bone, metres.
    pub bone: f32,
    /// It belongs to the rest of the body and does not move.
    pub fast: bool,
}

#[derive(Clone, Copy, Debug)]
struct Link {
    ends: [u32; 2],
    long: f32,
    /// How stiff, newtons a metre, how much longer it can be about, and how much of what is
    /// usual it holds.
    hard: f32,
    most: f32,
    even: f32,
}

/// Flesh in the thick: a grid of places tied to each other, that stretches far along its
/// fibres, splits easily between them, and so comes off in strips.
#[derive(Clone, Debug)]
pub struct Meat {
    pub grain: Grain,
    pub rest: Vec<Bit>,
    pub at: Vec<Vec3>,
    pub speed: Vec<Vec3>,
    /// Whether it still sticks to the bone it lay on.
    pub stuck: Vec<bool>,
    pub gone: Vec<bool>,
    /// Metres between two places.
    pub cell: f32,
    links: Vec<Link>,
    /// Pairs that were tied when it was whole.
    first: HashSet<[u32; 2]>,
    live: HashSet<[u32; 2]>,
    weigh: f32,
    news: Vec<Vec3>,
    left: f32,
}

/// Its surface: open flesh, and what was torn.
#[derive(Clone, Debug, Default)]
pub struct Raw {
    pub at: Vec<Vec3>,
    pub normal: Vec<Vec3>,
    /// Where each point was at rest.
    pub rest: Vec<Vec3>,
    /// 1 where it was torn or cut, 0 where it always was the outside.
    pub torn: Vec<f32>,
    /// Which place of the flesh it belongs to.
    pub of: Vec<u32>,
    pub faces: Vec<[u32; 3]>,
}

const STEP: f32 = 1.0 / 1920.0;
/// How far bundles slide beside each other before they part, as a share of how far apart they
/// lie. A guess.
const SLIDES: f32 = 0.35;

fn hash(p: IVec3, k: u32) -> f32 {
    let mut h = (p.x as u32).wrapping_mul(0x8da6_b343)
        ^ (p.y as u32).wrapping_mul(0xd816_3841)
        ^ (p.z as u32).wrapping_mul(0xcb1a_b31f)
        ^ k.wrapping_mul(0x9e37_79b9);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    ((h ^ (h >> 15)) & 0xff_ffff) as f32 / 16_777_215.0
}

/// Smooth noise from -1 to 1.
fn noise(p: Vec3, k: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let i = i.as_ivec3();
    let at = |x, y, z| hash(i + ivec3(x, y, z), k);
    let line = |y, z| at(0, y, z) * (1.0 - f.x) + at(1, y, z) * f.x;
    let face = |z| line(0, z) * (1.0 - f.y) + line(1, z) * f.y;
    2.0 * (face(0) * (1.0 - f.z) + face(1) * f.z) - 1.0
}

fn pair(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

impl Meat {
    /// Fills a box with flesh. `inside` says what is at a place, or nothing where there is no flesh.
    pub fn fill(
        grain: Grain,
        (low, high): (Vec3, Vec3),
        cell: f32,
        inside: impl Fn(Vec3) -> Option<Bit>,
    ) -> Self {
        let n = ((high - low) / cell).ceil().as_ivec3();
        let mut places = HashMap::new();
        let mut rest = Vec::new();
        for z in 0..=n.z {
            for y in 0..=n.y {
                for x in 0..=n.x {
                    let i = ivec3(x, y, z);
                    // Not in rank and file: nothing should tear along the grid.
                    let off = Vec3::from([1, 2, 3].map(|k| hash(i, k) - 0.5)) * 0.5;
                    if let Some(bit) = inside(low + (i.as_vec3() + off) * cell) {
                        places.insert(ivec3(x, y, z), rest.len() as u32);
                        rest.push(bit);
                    }
                }
            }
        }
        let mut links = Vec::new();
        let mut order: Vec<(&IVec3, &u32)> = places.iter().collect();
        order.sort_by_key(|p| *p.1);
        for (&i, &a) in order {
            for z in -1..=1i32 {
                for y in -1..=1i32 {
                    for x in -1..=1i32 {
                        let far = x.abs() + y.abs() + z.abs();
                        if (z, y, x) <= (0, 0, 0) || far == 3 {
                            continue;
                        }
                        let Some(&b) = places.get(&(i + ivec3(x, y, z))) else {
                            continue;
                        };
                        let (p, q) = (rest[a as usize], rest[b as usize]);
                        let way = q.at - p.at;
                        let long = way.length();
                        let along = (way / long)
                            .dot((p.fibre + q.fibre * p.fibre.dot(q.fibre).signum()).normalize())
                            .abs();
                        let c = along * along;
                        // Nothing alive is even: some bundles hold longer than others. Along its fibres
                        // a block gives way at its weakest place, so each tie holds more than the block.
                        let even =
                            1.0 + 1.9 * c + 0.25 * noise((p.at + q.at) * 0.5 / cell * 0.45, 9);
                        let seam = if p.muscle == q.muscle {
                            1.0
                        } else {
                            grain.seam
                        };
                        links.push(Link {
                            ends: [a, b],
                            long,
                            hard: (grain.across + (grain.along - grain.across) * c)
                                * cell
                                * 0.4
                                * seam,
                            most: (grain.splits + (grain.runs - grain.splits) * c.powf(1.5))
                                * even
                                * seam,
                            even: even * seam,
                        });
                    }
                }
            }
        }
        let live: HashSet<[u32; 2]> = links.iter().map(|l| pair(l.ends[0], l.ends[1])).collect();
        Self {
            grain,
            at: rest.iter().map(|b| b.at).collect(),
            speed: vec![Vec3::ZERO; rest.len()],
            stuck: rest.iter().map(|b| b.bone < 1.1 * cell).collect(),
            gone: vec![false; rest.len()],
            cell,
            links,
            first: live.clone(),
            live,
            weigh: grain.dense * cell.powi(3),
            rest,
            news: Vec::new(),
            left: 0.0,
        }
    }

    /// Where something gave way since this was last asked, for blood and sound.
    pub fn broke(&mut self) -> Vec<Vec3> {
        std::mem::take(&mut self.news)
    }

    /// What teeth get hold of at a place.
    pub fn grip(&self, p: Vec3, reach: f32) -> Vec<u32> {
        (0..self.at.len() as u32)
            .filter(|&i| !self.gone[i as usize] && self.at[i as usize].distance(p) < reach)
            .collect()
    }

    fn cut(&mut self, which: impl Fn(&Self, &Link) -> bool) -> usize {
        let links = std::mem::take(&mut self.links);
        let before = links.len();
        let (off, left): (Vec<Link>, Vec<Link>) = links.into_iter().partition(|l| which(self, l));
        self.links = left;
        for l in &off {
            let [a, b] = l.ends.map(|i| i as usize);
            self.live.remove(&pair(l.ends[0], l.ends[1]));
            self.news.push(0.5 * (self.at[a] + self.at[b]));
        }
        before - self.links.len()
    }

    /// Cheek teeth or a blade go through where the flesh is now: a plate round `middle`,
    /// facing `out`, `long` metres to both sides along `way` and `deep` to both sides across it.
    /// How many ties it cut.
    pub fn shear(&mut self, middle: Vec3, out: Vec3, way: Vec3, [long, deep]: [f32; 2]) -> usize {
        let out = out.normalize();
        let way = (way - out * way.dot(out)).normalize();
        let side = out.cross(way);
        self.cut(|s, l| {
            let [a, b] = l.ends.map(|i| s.at[i as usize] - middle);
            let (x, y) = (a.dot(out), b.dot(out));
            if (x < 0.0) == (y < 0.0) {
                return false;
            }
            let p = a.lerp(b, x / (x - y));
            (p.dot(way) / long).powi(2) + (p.dot(side) / deep).powi(2) < 1.0
        })
    }

    /// Bites off, as the flesh lay at rest, all ties that leave a piece.
    pub fn sever(&mut self, inside: impl Fn(Vec3) -> bool) -> usize {
        let own: Vec<bool> = self.rest.iter().map(|b| inside(b.at)).collect();
        for (s, o) in self.stuck.iter_mut().zip(&own) {
            *s &= !o;
        }
        self.cut(|_, l| own[l.ends[0] as usize] != own[l.ends[1] as usize])
    }

    /// Bites through everything that leads out of a ball round a place, as the flesh is now.
    pub fn snap(&mut self, middle: Vec3, reach: f32) -> usize {
        let own: Vec<bool> = self.at.iter().map(|p| p.distance(middle) < reach).collect();
        for i in 0..own.len() {
            self.stuck[i] &= !own[i];
        }
        self.cut(|_, l| own[l.ends[0] as usize] != own[l.ends[1] as usize])
    }

    /// Lets go of what was pulled further than `far` from its place.
    pub fn sheds(&mut self, far: f32) -> usize {
        let away: Vec<bool> = (0..self.at.len())
            .map(|i| self.at[i].distance(self.rest[i].at) > far)
            .collect();
        for (s, a) in self.stuck.iter_mut().zip(&away) {
            *s &= !a;
        }
        self.cut(|_, l| away[l.ends[0] as usize] != away[l.ends[1] as usize])
    }

    /// The longest tie now, as a share of what it was.
    pub fn longest(&self) -> f32 {
        let long =
            |l: &Link| self.at[l.ends[0] as usize].distance(self.at[l.ends[1] as usize]) / l.long;
        self.links.iter().map(long).fold(0.0, f32::max)
    }

    /// Mass of a single live cell in kilograms.
    pub fn cell_mass_kg(&self) -> f32 {
        self.weigh
    }

    /// Total mass of all remaining (not yet eaten) cells in kilograms.
    pub fn remaining_kg(&self) -> f32 {
        self.gone.iter().filter(|&&g| !g).count() as f32 * self.weigh
    }

    /// Mass of live cells selected by `mask` in kilograms.
    pub fn mass_of(&self, mask: &[bool]) -> f32 {
        self.gone
            .iter()
            .zip(mask)
            .filter(|&(&g, &m)| m && !g)
            .count() as f32
            * self.weigh
    }

    /// All that still hangs together with this place.
    pub fn whole(&self, point: u32) -> Vec<bool> {
        if point as usize >= self.at.len() {
            return vec![false; self.at.len()];
        }
        let mut round = vec![Vec::new(); self.at.len()];
        for l in &self.links {
            let [a, b] = l.ends;
            round[a as usize].push(b);
            round[b as usize].push(a);
        }
        let mut own = vec![false; self.at.len()];
        own[point as usize] = true;
        let mut next = vec![point];
        while let Some(i) = next.pop() {
            for &j in &round[i as usize] {
                if !std::mem::replace(&mut own[j as usize], true) {
                    next.push(j);
                }
            }
        }
        own
    }

    fn is_loose(&self, own: &[bool]) -> bool {
        (0..own.len()).all(|i| !own[i] || !(self.rest[i].fast || self.stuck[i]))
    }

    /// Whether what hangs together with this place holds on to the body no more.
    pub fn loose(&self, point: u32) -> bool {
        if point as usize >= self.at.len() {
            return false;
        }
        let own = self.whole(point);
        self.is_loose(&own)
    }

    /// Eaten mass in kilograms: removes all live cells hanging together with `point`
    /// if the component holds on to the body no more. Returns `0.0` if `point` is out
    /// of bounds, already eaten, or still attached.
    pub fn eat_kg(&mut self, point: u32) -> f32 {
        let p = point as usize;
        if p >= self.at.len() || self.gone[p] {
            return 0.0;
        }
        let own = self.whole(point);
        if !self.is_loose(&own) {
            return 0.0;
        }
        let mut removed = 0usize;
        for (g, &o) in self.gone.iter_mut().zip(&own) {
            if o && !*g {
                *g = true;
                removed += 1;
            }
        }
        if removed > 0 {
            self.links
                .retain(|l| !own[l.ends[0] as usize] && !own[l.ends[1] as usize]);
            self.live
                .retain(|l| !own[l[0] as usize] && !own[l[1] as usize]);
        }
        removed as f32 * self.weigh
    }

    /// It is eaten: all that hangs together with this place is gone. Nothing happens to what
    /// still belongs to the body.
    pub fn eat(&mut self, point: u32) -> bool {
        self.eat_kg(point) > 0.0
    }

    /// Single-pass removal of detached components with fewer than `least` live cells,
    /// skipping any component containing an index in `but`. Returns `(dropped_kg, piece_count)`.
    pub fn crumbs_kg(&mut self, least: usize, but: &[u32]) -> (f32, u32) {
        let n = self.at.len();
        let mut round = vec![Vec::new(); n];
        for l in &self.links {
            let [a, b] = l.ends;
            round[a as usize].push(b);
            round[b as usize].push(a);
        }
        let mut skip = vec![false; n];
        for &b in but {
            if let Some(slot) = skip.get_mut(b as usize) {
                *slot = true;
            }
        }
        let mut seen = self.gone.clone();
        let mut remove = vec![false; n];
        let mut removed = 0usize;
        let mut pieces = 0u32;
        for first in 0..n {
            if seen[first] {
                continue;
            }
            seen[first] = true;
            let mut comp = vec![first as u32];
            let mut head = 0;
            let mut held = self.rest[first].fast || self.stuck[first];
            let mut guarded = skip[first];
            while head < comp.len() {
                let i = comp[head] as usize;
                head += 1;
                for &j in &round[i] {
                    let ju = j as usize;
                    held |= self.rest[ju].fast || self.stuck[ju];
                    guarded |= skip[ju];
                    if !seen[ju] {
                        seen[ju] = true;
                        comp.push(j);
                    }
                }
            }
            if !held && !guarded && comp.len() < least {
                pieces += 1;
                for i in comp {
                    let iu = i as usize;
                    if !self.gone[iu] {
                        self.gone[iu] = true;
                        remove[iu] = true;
                        removed += 1;
                    }
                }
            }
        }
        if removed > 0 {
            self.links
                .retain(|l| !remove[l.ends[0] as usize] && !remove[l.ends[1] as usize]);
            self.live
                .retain(|l| !remove[l[0] as usize] && !remove[l[1] as usize]);
        }
        (removed as f32 * self.weigh, pieces)
    }

    /// Takes away what hangs on to nothing and has fewer places than this.
    pub fn crumbs(&mut self, least: usize, but: &[u32]) {
        let _ = self.crumbs_kg(least, but);
    }

    /// Lets time pass: `holds` are places and where teeth or hands take them, `free` says how
    /// much room a place has and which way out is.
    pub fn step(&mut self, time: f32, pull: Vec3, holds: &[(u32, Vec3)], free: Free) {
        self.left += time;
        let n = (self.left / STEP + 1e-3) as usize;
        self.left = (self.left - n as f32 * STEP).max(0.0);
        let from: Vec<Vec3> = holds.iter().map(|h| self.at[h.0 as usize]).collect();
        let mut inverse: Vec<f32> = (0..self.at.len())
            .map(|i| {
                if self.rest[i].fast || self.gone[i] {
                    0.0
                } else {
                    1.0 / self.weigh
                }
            })
            .collect();
        for h in holds {
            inverse[h.0 as usize] = 0.0;
        }
        for k in 0..n {
            let was = self.at.clone();
            for i in 0..self.at.len() {
                if inverse[i] > 0.0 {
                    self.speed[i] += pull * STEP;
                    self.at[i] += self.speed[i] * STEP;
                }
            }
            for (h, from) in holds.iter().zip(&from) {
                self.at[h.0 as usize] = from.lerp(h.1, (k + 1) as f32 / n as f32);
            }
            for l in &self.links {
                let [a, b] = l.ends.map(|i| i as usize);
                let (wa, wb) = (inverse[a], inverse[b]);
                if wa + wb == 0.0 {
                    continue;
                }
                let d = self.at[b] - self.at[a];
                let long = d.length().max(1e-6);
                // Near its end every fibre is straight and pulls hard.
                let much = (long / l.long - 1.0) / l.most;
                let hard = l.hard * (1.0 + 6.0 * much.clamp(0.0, 1.0).powi(2));
                let fix = d * ((long - l.long) / long / (wa + wb + 1.0 / (hard * STEP * STEP)));
                self.at[a] += fix * wa;
                self.at[b] -= fix * wb;
            }
            for i in 0..self.at.len() {
                if inverse[i] == 0.0 {
                    self.speed[i] = (self.at[i] - was[i]) / STEP;
                    continue;
                }
                let home = self.rest[i].at;
                if self.stuck[i] {
                    let off = self.at[i] - home;
                    self.at[i] -= off * 0.3;
                }
                let (room, out) = free(0, i as u32, self.at[i]);
                if room < 0.0 {
                    self.at[i] -= out * room;
                    let slid = self.at[i] - was[i];
                    self.at[i] -= (slid - out * slid.dot(out)) * 0.05;
                }
                let v = (self.at[i] - was[i]) / STEP;
                self.speed[i] = (v * (1.0 - 14.0 * STEP)).clamp_length_max(6.0);
            }
            if k % 8 == 7 || k + 1 == n {
                self.breaks();
            }
        }
    }

    fn breaks(&mut self) {
        let turned = self.turned();
        let lies: Vec<Vec3> = turned
            .iter()
            .zip(&self.rest)
            .map(|(t, b)| (*t * b.fibre).normalize_or(b.fibre))
            .collect();
        self.cut(|s, l| {
            let [a, b] = l.ends.map(|i| i as usize);
            let same = s.rest[a].fibre.dot(s.rest[b].fibre).signum();
            let was = (s.rest[a].fibre + s.rest[b].fibre * same).normalize_or(s.rest[a].fibre);
            let now = (lies[a] + lies[b] * same).normalize_or(lies[a]);
            let (x, r) = (s.at[b] - s.at[a], s.rest[b].at - s.rest[a].at);
            let (long, along) = (r.dot(was), x.dot(now));
            let (wide, across) = ((r - was * long).length(), (x - now * along).length());
            // Longer along the fibres, wider across them, and sliding beside each other.
            let runs = (along - long) * long.signum() / (s.grain.runs * long.abs() + SLIDES * wide);
            let splits = (across - wide).max(0.0) / (s.grain.splits * l.long);
            runs.powi(2) + splits.powi(2) > l.even.powi(2)
        });
        // Off the bone goes what its neighbours pull hard enough. The spring to the bone hides
        // how far they are, so ask them.
        let mut pulled = vec![(Vec3::ZERO, 0u32); self.at.len()];
        for l in &self.links {
            let [a, b] = l.ends.map(|i| i as usize);
            let off = (self.at[b] - self.at[a]) - (self.rest[b].at - self.rest[a].at);
            pulled[a].0 += off;
            pulled[a].1 += 1;
            pulled[b].0 -= off;
            pulled[b].1 += 1;
        }
        for i in 0..self.at.len() {
            let (off, n) = pulled[i];
            let most = self.grain.bone * (1.0 + 0.6 * noise(self.rest[i].at / self.cell * 0.6, 21));
            // What teeth hold goes with them, and lets go of the bone as well.
            let away = self.at[i].distance(self.rest[i].at) > most;
            let torn = n > 0 && (off / n as f32).length() > 0.5 * most;
            if self.stuck[i] && !self.rest[i].fast && (away || torn) {
                self.stuck[i] = false;
                self.news.push(self.at[i]);
            }
        }
    }

    /// How the flesh round each place is turned and stretched.
    fn turned(&self) -> Vec<Mat3> {
        let mut sums = vec![(Mat3::ZERO, Mat3::ZERO); self.at.len()];
        for l in &self.links {
            let [a, b] = l.ends.map(|i| i as usize);
            let (x, r) = (self.at[b] - self.at[a], self.rest[b].at - self.rest[a].at);
            let now = Mat3::from_cols(x * r.x, x * r.y, x * r.z);
            let was = Mat3::from_cols(r * r.x, r * r.y, r * r.z);
            for i in [a, b] {
                sums[i].0 += now;
                sums[i].1 += was;
            }
        }
        let little = Mat3::from_diagonal(Vec3::splat(0.6 * self.cell * self.cell));
        sums.iter()
            .map(|(now, was)| (*now + little) * (*was + little).inverse())
            .collect()
    }

    /// Its surface as it is now, in triangles of `fine` metres. `skin` says how far a place at
    /// rest was inside the flesh, metres, and `bone` how far it is from bone.
    pub fn raw(
        &self,
        fine: f32,
        skin: &(dyn Fn(Vec3) -> f32 + Sync),
        bone: &(dyn Fn(Vec3) -> f32 + Sync),
    ) -> Raw {
        self.raw_from(&self.voxels(fine, skin, bone))
    }

    /// The part of [`Meat::raw`] that stays the same whatever is torn.
    pub fn voxels(
        &self,
        fine: f32,
        skin: &(dyn Fn(Vec3) -> f32 + Sync),
        bone: &(dyn Fn(Vec3) -> f32 + Sync),
    ) -> Voxels {
        let (mut low, mut high) = (Vec3::MAX, Vec3::MIN);
        for b in &self.rest {
            low = low.min(b.at);
            high = high.max(b.at);
        }
        // The border places are the body's own and show nothing.
        let low = low - 1.5 * self.cell;
        let n = ((high + 1.5 * self.cell - low) / fine).ceil().as_ivec3() + 1;
        let mut near: HashMap<IVec3, Vec<u32>> = HashMap::new();
        for (i, b) in self.rest.iter().enumerate() {
            near.entry((b.at / self.cell).floor().as_ivec3())
                .or_default()
                .push(i as u32);
        }
        let of = |p: Vec3| -> (u32, f32, Vec3, f32) {
            let nearest = |p: Vec3| {
                let c = (p / self.cell).floor().as_ivec3();
                let mut best = (OUT, f32::MAX);
                for z in -1..=1i32 {
                    for y in -1..=1i32 {
                        for x in -1..=1 {
                            for &i in near.get(&(c + ivec3(x, y, z))).into_iter().flatten() {
                                let d = self.rest[i as usize].at.distance_squared(p);
                                if d < best.1 {
                                    best = (i, d);
                                }
                            }
                        }
                    }
                }
                best.0
            };
            let deep = skin(p);
            if deep <= 0.0 {
                return (OUT, deep, p, 0.0);
            }
            let hard = bone(p);
            if hard <= 0.0 {
                return (BONE, deep, p, hard);
            }
            let first = nearest(p);
            if first == OUT {
                return (BODY, deep, p, hard);
            }
            // Bundles of fibres end each at its own place: a break has a ragged end, and
            // a split runs clean between two bundles.
            let f = self.rest[first as usize].fibre;
            let (u, v) = f.any_orthonormal_pair();
            let k = 1.0 / self.cell;
            let q = Vec3::new(p.dot(u), p.dot(v), 0.0);
            let slow = p.dot(f) * k * 0.15;
            let jut = 0.95 * noise(q * k * 1.6 + Vec3::Z * slow, 31)
                + 0.55 * noise(q * k * 4.5 + Vec3::Z * slow, 32);
            let side = 0.35
                * Vec3::new(
                    noise(p * k * 0.8, 33),
                    noise(p * k * 0.8, 34),
                    noise(p * k * 0.8, 35),
                );
            let q = p + (f * jut + side) * self.cell;
            let i = nearest(q);
            (if i == OUT { first } else { i }, deep, q, hard)
        };
        let all = (n.x * n.y * n.z) as usize;
        let many = std::thread::available_parallelism().map_or(4, usize::from);
        let mut is = vec![(OUT, 0.0, Vec3::ZERO, 0.0); all];
        let row = all.div_ceil(many);
        std::thread::scope(|s| {
            for (k, part) in is.chunks_mut(row).enumerate() {
                let of = &of;
                s.spawn(move || {
                    for (j, v) in part.iter_mut().enumerate() {
                        let i = (k * row + j) as i32;
                        let c = ivec3(i % n.x, i / n.x % n.y, i / n.x / n.y);
                        *v = of(low + c.as_vec3() * fine);
                    }
                });
            }
        });
        Voxels { low, n, fine, is }
    }

    /// The surface from voxels made before.
    pub fn raw_from(&self, v: &Voxels) -> Raw {
        let n = v.n;
        let at = |c: IVec3| {
            let (who, deep, ..) = v.is[(c.x + n.x * (c.y + n.y * c.z)) as usize];
            // What is eaten is not there.
            if who < BODY && self.gone[who as usize] {
                (OUT, deep, true)
            } else {
                (who, deep, false)
            }
        };
        // What a place still hangs on.
        let mut round: Vec<Vec<u32>> = vec![Vec::new(); self.at.len()];
        for l in &self.links {
            let [a, b] = l.ends;
            round[a as usize].push(b);
            round[b as usize].push(a);
        }
        // Two places that touch hang together if there is a short way from one to the other.
        let known: RefCell<HashMap<[u32; 2], bool>> = RefCell::default();
        let near = |two: [u32; 2]| -> bool {
            if self.first.contains(&two) {
                return self.live.contains(&two);
            }
            if let Some(&k) = known.borrow().get(&two) {
                return k;
            }
            let [a, b] = two.map(|i| i as usize);
            let from: Vec<u32> = round[a]
                .iter()
                .flat_map(|&i| &round[i as usize])
                .copied()
                .collect();
            // Not when that way is a long one by now.
            let far = self.at[a].distance(self.at[b]) / self.rest[a].at.distance(self.rest[b].at);
            let yes = far < 1.5 && round[a].iter().chain(&from).any(|i| round[b].contains(i));
            known.borrow_mut().insert(two, yes);
            yes
        };
        let joined = |a: u32, b: u32| -> bool {
            if a == b {
                return true;
            }
            let (a, b) = (a.min(b), a.max(b));
            match (a >= BODY, b) {
                (true, _) => b != OUT,
                // The body stays where it is: what was pulled away from it let go.
                (false, BODY) => {
                    let i = a as usize;
                    self.rest[i].fast || self.at[i].distance(self.rest[i].at) < 0.6 * self.cell
                }
                (false, BONE) => self.stuck[a as usize] || self.rest[a as usize].fast,
                (false, OUT) => false,
                _ => near(pair(a, b)),
            }
        };
        // Between two places of the flesh the border runs where both are as near, not in steps.
        let border = |a: IVec3, b: IVec3| -> f32 {
            let [p, q] = [a, b].map(|c| v.is[(c.x + n.x * (c.y + n.y * c.z)) as usize]);
            if (p.0 == BONE) != (q.0 == BONE) && p.0 != OUT && q.0 != OUT {
                return p.3 / (p.3 - q.3);
            }
            if p.0 >= BODY || q.0 >= BODY {
                return 0.5;
            }
            let [i, j] = [p.0, q.0].map(|i| self.rest[i as usize].at);
            let more = |x: Vec3| x.distance_squared(i) - x.distance_squared(j);
            let (x, y) = (more(p.2), more(q.2));
            x / (x - y)
        };
        let mut raw = Raw::default();
        let mut own: HashMap<(IVec3, u32), u32> = HashMap::new();
        let corners: [IVec3; 8] =
            std::array::from_fn(|i| ivec3(i as i32 & 1, i as i32 >> 1 & 1, i as i32 >> 2 & 1));
        // The point of a cell for the part of it that hangs together with the voxel `c`.
        let mut point = |raw: &mut Raw, cell: IVec3, c: IVec3| -> u32 {
            let whose = corners.map(|k| at(cell + k));
            let mut part: [usize; 8] = std::array::from_fn(|i| i);
            for i in 0..8 {
                for k in [1, 2, 4] {
                    let j = i | k;
                    if j != i && part[i] != part[j] && joined(whose[i].0, whose[j].0) {
                        let (a, b) = (part[i].min(part[j]), part[i].max(part[j]));
                        part.iter_mut().filter(|p| **p == b).for_each(|p| *p = a);
                    }
                }
            }
            let me = corners.iter().position(|&k| cell + k == c).unwrap_or(0);
            let group = part[me] as u32;
            *own.entry((cell, group)).or_insert_with(|| {
                let (mut sum, mut many, mut torn) = (Vec3::ZERO, 0.0, 0.0);
                for i in 0..8 {
                    for k in [1, 2, 4] {
                        let j = i | k;
                        if j == i || (part[i] == part[me]) == (part[j] == part[me]) {
                            continue;
                        }
                        let (a, b) = (whose[i], whose[j]);
                        let air = |w: (u32, f32, bool)| w.0 == OUT && !w.2;
                        let t = if air(a) != air(b) {
                            a.1 / (a.1 - b.1)
                        } else {
                            torn += 1.0;
                            border(cell + corners[i], cell + corners[j])
                        };
                        let t = if t.is_finite() {
                            t.clamp(0.05, 0.95)
                        } else {
                            0.5
                        };
                        sum += corners[i].as_vec3().lerp(corners[j].as_vec3(), t);
                        many += 1.0;
                    }
                }
                let p = v.low + (cell.as_vec3() + sum / f32::max(many, 1.0)) * v.fine;
                raw.rest.push(p);
                raw.torn.push(torn / f32::max(many, 1.0));
                raw.of.push(whose[me].0);
                raw.rest.len() as u32 - 1
            })
        };
        for z in 1..n.z - 1 {
            for y in 1..n.y - 1 {
                for x in 1..n.x - 1 {
                    let c = ivec3(x, y, z);
                    let a = at(c).0;
                    for (axis, u, w) in [
                        (IVec3::X, IVec3::Y, IVec3::Z),
                        (IVec3::Y, IVec3::Z, IVec3::X),
                        (IVec3::Z, IVec3::X, IVec3::Y),
                    ] {
                        let d = c + axis;
                        let b = at(d).0;
                        if joined(a, b) {
                            continue;
                        }
                        let round = [c - u - w, c - w, c, c - u];
                        for (own, from, turn) in [(a, c, false), (b, d, true)] {
                            if own >= BODY {
                                continue;
                            }
                            let q = round.map(|k| point(&mut raw, k, from));
                            for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                                if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                                    continue;
                                }
                                raw.faces.push(if turn { [t[0], t[2], t[1]] } else { t });
                            }
                        }
                    }
                }
            }
        }
        raw.even(6);
        self.pose(&mut raw, &round);
        raw
    }

    /// Whether the surface still has the shape it had when this number was the same: it changes
    /// with everything that breaks or is eaten.
    pub fn shape(&self) -> [usize; 3] {
        let count = |of: &[bool]| of.iter().filter(|x| **x).count();
        [self.links.len(), count(&self.gone), count(&self.stuck)]
    }

    /// Moves a surface from [`Meat::raw_from`] along with the flesh, without a look at what tore
    /// since: many times quicker.
    pub fn moves(&self, raw: &mut Raw) {
        let mut round: Vec<Vec<u32>> = vec![Vec::new(); self.at.len()];
        for l in &self.links {
            let [a, b] = l.ends;
            round[a as usize].push(b);
            round[b as usize].push(a);
        }
        self.pose(raw, &round);
    }

    /// Takes a surface at rest to where the flesh is now.
    fn pose(&self, raw: &mut Raw, round: &[Vec<u32>]) {
        let turned = self.turned();
        raw.at = raw
            .rest
            .iter()
            .zip(&raw.of)
            .map(|(&p, &of)| {
                let (mut sum, mut all) = (Vec3::ZERO, 0.0);
                for i in std::iter::once(of).chain(round[of as usize].iter().copied()) {
                    let i = i as usize;
                    let off = p - self.rest[i].at;
                    let w = (1.0 - off.length_squared() / (1.9 * self.cell).powi(2))
                        .max(0.02)
                        .powi(3);
                    sum += (self.at[i] + turned[i] * off) * w;
                    all += w;
                }
                sum / all
            })
            .collect();
        raw.face();
    }
}

const OUT: u32 = u32::MAX;
const BONE: u32 = u32::MAX - 1;
/// The rest of the body.
const BODY: u32 = u32::MAX - 2;

/// Which place of the flesh each small cube belongs to.
#[derive(Clone, Debug)]
pub struct Voxels {
    low: Vec3,
    n: IVec3,
    fine: f32,
    /// Whose it is, how deep under the skin, where its place was looked for, and how far off bone it is.
    is: Vec<(u32, f32, Vec3, f32)>,
}

impl Raw {
    /// Takes the steps of the cubes out, and lets the shape neither shrink nor lose its edges.
    fn even(&mut self, times: usize) {
        let mut near: Vec<Vec<u32>> = vec![Vec::new(); self.rest.len()];
        for t in &self.faces {
            for k in 0..3 {
                for j in [t[(k + 1) % 3], t[(k + 2) % 3]] {
                    if !near[t[k] as usize].contains(&j) {
                        near[t[k] as usize].push(j);
                    }
                }
            }
        }
        for step in 0..2 * times {
            let k = if step % 2 == 0 { 0.55 } else { -0.50 };
            let new: Vec<Vec3> = (0..self.rest.len())
                .map(|i| {
                    let own = &near[i];
                    if own.is_empty() {
                        return self.rest[i];
                    }
                    let mean =
                        own.iter().map(|&j| self.rest[j as usize]).sum::<Vec3>() / own.len() as f32;
                    // The old outside is smooth already.
                    self.rest[i].lerp(mean, k * self.torn[i].max(0.15))
                })
                .collect();
            self.rest = new;
        }
    }

    fn face(&mut self) {
        self.normal = vec![Vec3::ZERO; self.at.len()];
        for t in &self.faces {
            let [a, b, c] = t.map(|i| self.at[i as usize]);
            let n = (b - a).cross(c - a);
            t.iter().for_each(|&i| self.normal[i as usize] += n);
        }
        for n in &mut self.normal {
            *n = n.normalize_or(Vec3::Y);
        }
    }
}

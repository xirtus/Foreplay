use crate::fast::{Csr, FastU64Map, FastU64Set, color_order, edge_key};
use crate::sheet::Free;
use bevy_math::{IVec3, Mat3, Vec3, ivec3};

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
    inv_long: f32,
    /// How stiff, newtons a metre, how much longer it can be about, and how much of what is
    /// usual it holds.
    hard: f32,
    inv_most: f32,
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
    first: FastU64Set,
    live: FastU64Set,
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

#[inline(always)]
fn pair(a: u32, b: u32) -> u64 {
    edge_key(a, b)
}

fn build_link_csr(n: usize, links: &[Link]) -> Csr {
    let mut start = vec![0u32; n + 1];
    for l in links {
        start[l.ends[0] as usize + 1] += 1;
        start[l.ends[1] as usize + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut cur = start[..n].to_vec();
    let mut list = vec![0u32; start[n] as usize];
    for l in links {
        let [a, b] = l.ends;
        let pa = cur[a as usize] as usize;
        cur[a as usize] += 1;
        list[pa] = b;
        let pb = cur[b as usize] as usize;
        cur[b as usize] += 1;
        list[pb] = a;
    }
    Csr { start, list }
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
        let (gx, gy, gz) = ((n.x + 1) as usize, (n.y + 1) as usize, (n.z + 1) as usize);
        let mut grid = vec![u32::MAX; gx * gy * gz];
        let mut rest = Vec::new();
        let mut coords = Vec::new();
        for z in 0..=n.z {
            for y in 0..=n.y {
                let base = (z as usize * gy + y as usize) * gx;
                for x in 0..=n.x {
                    let i = ivec3(x, y, z);
                    // Not in rank and file: nothing should tear along the grid.
                    let off = Vec3::from([1, 2, 3].map(|k| hash(i, k) - 0.5)) * 0.5;
                    if let Some(bit) = inside(low + (i.as_vec3() + off) * cell) {
                        let id = rest.len() as u32;
                        grid[base + x as usize] = id;
                        coords.push(i);
                        rest.push(bit);
                    }
                }
            }
        }
        let mut links = Vec::new();
        for (a, &i) in coords.iter().enumerate() {
            let a = a as u32;
            for dz in -1..=1i32 {
                let z = i.z + dz;
                if z < 0 || z > n.z {
                    continue;
                }
                for dy in -1..=1i32 {
                    let y = i.y + dy;
                    if y < 0 || y > n.y {
                        continue;
                    }
                    for dx in -1..=1i32 {
                        let far = dx.abs() + dy.abs() + dz.abs();
                        if (dz, dy, dx) <= (0, 0, 0) || far == 3 {
                            continue;
                        }
                        let x = i.x + dx;
                        if x < 0 || x > n.x {
                            continue;
                        }
                        let b = grid[(z as usize * gy + y as usize) * gx + x as usize];
                        if b == u32::MAX {
                            continue;
                        }
                        let (p, q) = (rest[a as usize], rest[b as usize]);
                        let way = q.at - p.at;
                        let long = way.length();
                        let inv_long = 1.0 / long;
                        let along = (way * inv_long)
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
                        let most = (grain.splits + (grain.runs - grain.splits) * c.powf(1.5))
                            * even
                            * seam;
                        links.push(Link {
                            ends: [a, b],
                            long,
                            inv_long,
                            hard: (grain.across + (grain.along - grain.across) * c)
                                * cell
                                * 0.4
                                * seam,
                            inv_most: 1.0 / most,
                            even: even * seam,
                        });
                    }
                }
            }
        }
        let mut live = FastU64Set::with_capacity(links.len());
        for l in &links {
            live.insert(pair(l.ends[0], l.ends[1]));
        }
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
        let mut removed = 0usize;
        let mut i = 0usize;
        while i < self.links.len() {
            let l = self.links[i];
            if which(self, &l) {
                let [a, b] = l.ends.map(|e| e as usize);
                self.live.remove(pair(l.ends[0], l.ends[1]));
                self.news.push(0.5 * (self.at[a] + self.at[b]));
                self.links.swap_remove(i);
                removed += 1;
            } else {
                i += 1;
            }
        }
        removed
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

    /// All that still hangs together with this place.
    pub fn whole(&self, point: u32) -> Vec<bool> {
        let round = build_link_csr(self.at.len(), &self.links);
        let mut own = vec![false; self.at.len()];
        own[point as usize] = true;
        let mut next = vec![point];
        while let Some(i) = next.pop() {
            for &j in round.row(i as usize) {
                if !std::mem::replace(&mut own[j as usize], true) {
                    next.push(j);
                }
            }
        }
        own
    }

    /// Whether what hangs together with this place holds on to the body no more.
    pub fn loose(&self, point: u32) -> bool {
        let own = self.whole(point);
        (0..own.len()).all(|i| !own[i] || !(self.rest[i].fast || self.stuck[i]))
    }

    /// It is eaten: all that hangs together with this place is gone. Nothing happens to what
    /// still belongs to the body.
    pub fn eat(&mut self, point: u32) -> bool {
        let own = self.whole(point);
        if (0..own.len()).any(|i| own[i] && (self.rest[i].fast || self.stuck[i])) {
            return false;
        }
        self.gone.iter_mut().zip(&own).for_each(|(g, o)| *g |= o);
        self.links.retain(|l| !own[l.ends[0] as usize]);
        let mut next_live = FastU64Set::with_capacity(self.links.len());
        for l in &self.links {
            next_live.insert(pair(l.ends[0], l.ends[1]));
        }
        self.live = next_live;
        true
    }

    /// Takes away what hangs on to nothing and has fewer places than this.
    pub fn crumbs(&mut self, least: usize, but: &[u32]) {
        let round = build_link_csr(self.at.len(), &self.links);
        let mut seen = self.gone.clone();
        let mut comp = Vec::new();
        let mut ate_any = false;
        for start in 0..self.at.len() {
            if seen[start] {
                continue;
            }
            comp.clear();
            seen[start] = true;
            comp.push(start as u32);
            let mut done = 0;
            let mut held = false;
            while done < comp.len() {
                let v = comp[done] as usize;
                done += 1;
                held |= self.rest[v].fast || self.stuck[v];
                for &j in round.row(v) {
                    if !std::mem::replace(&mut seen[j as usize], true) {
                        comp.push(j);
                    }
                }
            }
            if !held && comp.len() < least && but.iter().all(|&b| !comp.contains(&b)) {
                for &i in &comp {
                    self.gone[i as usize] = true;
                }
                ate_any = true;
            }
        }
        if ate_any {
            self.links.retain(|l| !self.gone[l.ends[0] as usize]);
            let mut next_live = FastU64Set::with_capacity(self.links.len());
            for l in &self.links {
                next_live.insert(pair(l.ends[0], l.ends[1]));
            }
            self.live = next_live;
        }
    }

    /// Lets time pass: `holds` are places and where teeth or hands take them, `free` says how
    /// much room a place has and which way out is.
    pub fn step(&mut self, time: f32, pull: Vec3, holds: &[(u32, Vec3)], free: Free) {
        self.left += time;
        let n = (self.left / STEP + 1e-3) as usize;
        self.left = (self.left - n as f32 * STEP).max(0.0);
        if n == 0 {
            return;
        }
        let len = self.at.len();
        let from: Vec<Vec3> = holds.iter().map(|h| self.at[h.0 as usize]).collect();
        let inv_mass = 1.0 / self.weigh;
        let mut inverse: Vec<f32> = (0..len)
            .map(|i| {
                if self.rest[i].fast || self.gone[i] {
                    0.0
                } else {
                    inv_mass
                }
            })
            .collect();
        for h in holds {
            inverse[h.0 as usize] = 0.0;
        }
        let step_sq = STEP * STEP;
        let inv_step = 1.0 / STEP;
        let damp = 1.0 - 14.0 * STEP;
        let pull_step = pull * STEP;
        let inv_n = 1.0 / n as f32;
        let mut was = vec![Vec3::ZERO; len];
        let mut sums = Vec::new();
        let mut lies = Vec::new();
        let mut pulled = Vec::new();
        #[derive(Clone, Copy)]
        struct LiveLink {
            a: u32,
            b: u32,
            wa: f32,
            wb: f32,
            long: f32,
            long_sq: f32,
            inv_long: f32,
            hard_dt2: f32,
            inv_most: f32,
            c0: f32,
            w_sum: f32,
        }
        let mut active_links = Vec::with_capacity(self.links.len());
        let mut link_len = usize::MAX;
        let rebuild_active = |links: &[Link], out: &mut Vec<LiveLink>| {
            out.clear();
            for l in links {
                let [a, b] = l.ends;
                let wa = inverse[a as usize];
                let wb = inverse[b as usize];
                let w_sum = wa + wb;
                if w_sum == 0.0 {
                    continue;
                }
                let hard_dt2 = l.hard * step_sq;
                out.push(LiveLink {
                    a,
                    b,
                    wa,
                    wb,
                    long: l.long,
                    long_sq: l.long * l.long,
                    inv_long: l.inv_long,
                    hard_dt2,
                    inv_most: l.inv_most,
                    c0: 1.0 / (w_sum + 1.0 / hard_dt2),
                    w_sum,
                });
            }
            color_order(len, out, |l| (l.a, l.b));
        };
        for k in 0..n {
            if self.links.len() != link_len {
                rebuild_active(&self.links, &mut active_links);
                link_len = self.links.len();
            }
            was.copy_from_slice(&self.at);
            for i in 0..len {
                if inverse[i] > 0.0 {
                    self.speed[i] += pull_step;
                    self.at[i] += self.speed[i] * STEP;
                }
            }
            let frac = (k + 1) as f32 * inv_n;
            for (h, from) in holds.iter().zip(&from) {
                self.at[h.0 as usize] = from.lerp(h.1, frac);
            }
            for l in &active_links {
                let a = l.a as usize;
                let b = l.b as usize;
                let d = self.at[b] - self.at[a];
                let d2 = d.length_squared();
                let long = d2.sqrt().max(1e-6);
                let coeff = if d2 <= l.long_sq {
                    l.c0
                } else {
                    let much = ((long * l.inv_long - 1.0) * l.inv_most).clamp(0.0, 1.0);
                    let h = l.hard_dt2 * (1.0 + 6.0 * much * much);
                    h / (l.w_sum * h + 1.0)
                };
                let fix = d * ((1.0 - l.long / long) * coeff);
                self.at[a] += fix * l.wa;
                self.at[b] -= fix * l.wb;
            }
            for i in 0..len {
                if inverse[i] == 0.0 {
                    self.speed[i] = (self.at[i] - was[i]) * inv_step;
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
                let v = (self.at[i] - was[i]) * inv_step;
                self.speed[i] = (v * damp).clamp_length_max(6.0);
            }
            if k % 8 == 7 || k + 1 == n {
                self.breaks_with(&mut sums, &mut lies, &mut pulled);
            }
        }
    }

    fn breaks_with(
        &mut self,
        sums: &mut Vec<(Mat3, Mat3)>,
        lies: &mut Vec<Vec3>,
        pulled: &mut Vec<(Vec3, u32)>,
    ) {
        let len = self.at.len();
        self.turned_into(sums);
        let little = Mat3::from_diagonal(Vec3::splat(0.6 * self.cell * self.cell));
        lies.clear();
        lies.extend(sums.iter().zip(&self.rest).map(|((now, was), b)| {
            let t = (*now + little) * (*was + little).inverse();
            (t * b.fibre).normalize_or(b.fibre)
        }));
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
            runs * runs + splits * splits > l.even * l.even
        });
        // Off the bone goes what its neighbours pull hard enough.
        pulled.clear();
        pulled.resize(len, (Vec3::ZERO, 0u32));
        for l in &self.links {
            let [a, b] = l.ends.map(|i| i as usize);
            let off = (self.at[b] - self.at[a]) - (self.rest[b].at - self.rest[a].at);
            pulled[a].0 += off;
            pulled[a].1 += 1;
            pulled[b].0 -= off;
            pulled[b].1 += 1;
        }
        let inv_cell = 1.0 / self.cell;
        for i in 0..len {
            if !self.stuck[i] || self.rest[i].fast {
                continue;
            }
            let (off, n) = pulled[i];
            let most = self.grain.bone * (1.0 + 0.6 * noise(self.rest[i].at * (inv_cell * 0.6), 21));
            let away = self.at[i].distance_squared(self.rest[i].at) > most * most;
            let torn = n > 0 && (off / n as f32).length_squared() > (0.5 * most) * (0.5 * most);
            if away || torn {
                self.stuck[i] = false;
                self.news.push(self.at[i]);
            }
        }
    }

    /// How the flesh round each place is turned and stretched, reusing `sums`.
    fn turned_into(&self, sums: &mut Vec<(Mat3, Mat3)>) {
        sums.clear();
        sums.resize(self.at.len(), (Mat3::ZERO, Mat3::ZERO));
        for l in &self.links {
            let [a, b] = l.ends.map(|i| i as usize);
            let (x, r) = (self.at[b] - self.at[a], self.rest[b].at - self.rest[a].at);
            let now = Mat3::from_cols(x * r.x, x * r.y, x * r.z);
            let was = Mat3::from_cols(r * r.x, r * r.y, r * r.z);
            sums[a].0 += now;
            sums[a].1 += was;
            sums[b].0 += now;
            sums[b].1 += was;
        }
    }

    fn turned(&self) -> Vec<Mat3> {
        let mut sums = Vec::new();
        self.turned_into(&mut sums);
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
        let inv_cell = 1.0 / self.cell;
        let (mut clo, mut chi) = (IVec3::MAX, IVec3::MIN);
        for b in &self.rest {
            let c = (b.at * inv_cell).floor().as_ivec3();
            clo = clo.min(c);
            chi = chi.max(c);
        }
        let cd = chi - clo + IVec3::ONE;
        let (gx, gy, gz) = (cd.x as usize, cd.y as usize, cd.z as usize);
        let mut g_start = vec![0u32; gx * gy * gz + 1];
        for b in &self.rest {
            let c = (b.at * inv_cell).floor().as_ivec3() - clo;
            g_start[(c.z as usize * gy + c.y as usize) * gx + c.x as usize + 1] += 1;
        }
        for i in 0..gx * gy * gz {
            g_start[i + 1] += g_start[i];
        }
        let mut cur = g_start[..gx * gy * gz].to_vec();
        let mut g_list = vec![0u32; self.rest.len()];
        for (idx, b) in self.rest.iter().enumerate() {
            let c = (b.at * inv_cell).floor().as_ivec3() - clo;
            let cell_i = (c.z as usize * gy + c.y as usize) * gx + c.x as usize;
            let pos = cur[cell_i] as usize;
            cur[cell_i] += 1;
            g_list[pos] = idx as u32;
        }
        let of = |p: Vec3| -> (u32, f32, Vec3, f32) {
            let nearest = |p: Vec3| {
                let c = (p * inv_cell).floor().as_ivec3() - clo;
                let mut best = (OUT, f32::MAX);
                let z0 = (c.z - 1).max(0) as usize;
                let z1 = (c.z + 1).min(cd.z - 1);
                let y0 = (c.y - 1).max(0) as usize;
                let y1 = (c.y + 1).min(cd.y - 1);
                let x0 = (c.x - 1).max(0) as usize;
                let x1 = (c.x + 1).min(cd.x - 1);
                if z1 < z0 as i32 || y1 < y0 as i32 || x1 < x0 as i32 {
                    return OUT;
                }
                for z in z0..=z1 as usize {
                    let zb = z * gy;
                    for y in y0..=y1 as usize {
                        let yb = (zb + y) * gx;
                        for x in x0..=x1 as usize {
                            let ci = yb + x;
                            for &i in &g_list[g_start[ci] as usize..g_start[ci + 1] as usize] {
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
            let q = Vec3::new(p.dot(u), p.dot(v), 0.0);
            let slow = p.dot(f) * inv_cell * 0.15;
            let jut = 0.95 * noise(q * (inv_cell * 1.6) + Vec3::Z * slow, 31)
                + 0.55 * noise(q * (inv_cell * 4.5) + Vec3::Z * slow, 32);
            let pk = p * (inv_cell * 0.8);
            let side = 0.35 * Vec3::new(noise(pk, 33), noise(pk, 34), noise(pk, 35));
            let q = p + (f * jut + side) * self.cell;
            let i = nearest(q);
            (if i == OUT { first } else { i }, deep, q, hard)
        };
        let (nx, ny, nz) = (n.x as usize, n.y as usize, n.z as usize);
        let plane = nx * ny;
        let mut is = vec![(OUT, 0.0, Vec3::ZERO, 0.0); plane * nz];
        let many = std::thread::available_parallelism().map_or(4, usize::from);
        let z_chunk = nz.div_ceil(many);
        std::thread::scope(|s| {
            for (ci, slab) in is.chunks_mut(z_chunk * plane).enumerate() {
                let z0 = ci * z_chunk;
                let of = &of;
                s.spawn(move || {
                    for (dz, layer) in slab.chunks_mut(plane).enumerate() {
                        let pz = low.z + (z0 + dz) as f32 * fine;
                        for (y, row) in layer.chunks_mut(nx).enumerate() {
                            let py = low.y + y as f32 * fine;
                            for (x, v) in row.iter_mut().enumerate() {
                                *v = of(Vec3::new(low.x + x as f32 * fine, py, pz));
                            }
                        }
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
        let round = build_link_csr(self.at.len(), &self.links);
        // Two places that touch hang together if there is a short way from one to the other.
        let mut known = FastU64Map::<bool>::with_capacity(256);
        let mut near = |two: u64| -> bool {
            if self.first.contains(two) {
                return self.live.contains(two);
            }
            if let Some(k) = known.get(two) {
                return k;
            }
            let (a, b) = ((two >> 32) as usize, two as u32 as usize);
            let far = self.at[a].distance(self.at[b]) / self.rest[a].at.distance(self.rest[b].at);
            let ra = round.row(a);
            let rb = round.row(b);
            let yes = far < 1.5
                && (ra.iter().any(|x| rb.contains(x))
                    || ra.iter().any(|&i| round.row(i as usize).iter().any(|x| rb.contains(x))));
            known.insert(two, yes);
            yes
        };
        let mut joined = |a: u32, b: u32| -> bool {
            if a == b {
                return true;
            }
            let (a, b) = (a.min(b), a.max(b));
            match (a >= BODY, b) {
                (true, _) => b != OUT,
                // The body stays where it is: what was pulled away from it let go.
                (false, BODY) => {
                    let i = a as usize;
                    self.rest[i].fast
                        || self.at[i].distance_squared(self.rest[i].at)
                            < (0.6 * self.cell) * (0.6 * self.cell)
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
        let mut own = FastU64Map::<u32>::with_capacity(self.at.len() * 4);
        let corners: [IVec3; 8] =
            std::array::from_fn(|i| ivec3(i as i32 & 1, i as i32 >> 1 & 1, i as i32 >> 2 & 1));
        let stride_y = n.x as usize;
        let stride_z = stride_y * n.y as usize;
        // The point of a cell for the part of it that hangs together with the voxel `c`.
        let mut point = |raw: &mut Raw, joined: &mut dyn FnMut(u32, u32) -> bool, cell: IVec3, c: IVec3| -> u32 {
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
            let flat = cell.x as usize + cell.y as usize * stride_y + cell.z as usize * stride_z;
            let key = ((flat as u64) << 3) | u64::from(group);
            own.get_or_insert_with(key, || {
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
                        let round_c = [c - u - w, c - w, c, c - u];
                        for (own_id, from, turn) in [(a, c, false), (b, d, true)] {
                            if own_id >= BODY {
                                continue;
                            }
                            let q = round_c.map(|k| point(&mut raw, &mut joined, k, from));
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
        let round = build_link_csr(self.at.len(), &self.links);
        self.pose(raw, &round);
    }

    /// Takes a surface at rest to where the flesh is now.
    fn pose(&self, raw: &mut Raw, round: &Csr) {
        let turned = self.turned();
        let inv_rad_sq = 1.0 / ((1.9 * self.cell) * (1.9 * self.cell));
        raw.at = raw
            .rest
            .iter()
            .zip(&raw.of)
            .map(|(&p, &of)| {
                let (mut sum, mut all) = (Vec3::ZERO, 0.0);
                for i in std::iter::once(of).chain(round.row(of as usize).iter().copied()) {
                    let i = i as usize;
                    let off = p - self.rest[i].at;
                    let t = (1.0 - off.length_squared() * inv_rad_sq).max(0.02);
                    let w = t * t * t;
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
        let n = self.rest.len();
        let mut near: Vec<Vec<u32>> = vec![Vec::new(); n];
        for t in &self.faces {
            for k in 0..3 {
                let row = &mut near[t[k] as usize];
                for j in [t[(k + 1) % 3], t[(k + 2) % 3]] {
                    if !row.contains(&j) {
                        row.push(j);
                    }
                }
            }
        }
        let mut next = vec![Vec3::ZERO; n];
        for step in 0..2 * times {
            let k = if step % 2 == 0 { 0.55 } else { -0.50 };
            for i in 0..n {
                let own = &near[i];
                if own.is_empty() {
                    next[i] = self.rest[i];
                    continue;
                }
                let mean =
                    own.iter().map(|&j| self.rest[j as usize]).sum::<Vec3>() / own.len() as f32;
                // The old outside is smooth already.
                next[i] = self.rest[i].lerp(mean, k * self.torn[i].max(0.15));
            }
            std::mem::swap(&mut self.rest, &mut next);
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

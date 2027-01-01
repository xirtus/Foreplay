//! Broken snow: rigid lumps that split again on impact, grains, and airborne powder.
use crate::field::*;
use crate::util::*;
use crate::volume::{FAR, World};
use foreplay_lattice::pile::{Habit, Pile, Plane, Stone};
use foreplay_lattice::shatter::Stuff;

pub const SHAPES: usize = 10;
/// The first shapes are rounded clumps, the others cleaved blocks.
const ROUND: u32 = 3;
/// Most solid pieces that one break leaves; what is finer still flies as grains.
const PIECES: usize = 240;
/// Pieces smaller than this radius fall, bounce and lie on the snow, but do not lean on others: three
/// in four pieces of a break are such crumbs, and nobody sees what a single one rests on.
const CRUMB: f32 = 0.008;
/// Most pieces that lean on each other at once, the biggest first: about a quarter of a frame's time.
const LEAN: usize = 1200;
/// What fresh faces of snow hold on to each other with, in Pa, once they touch: about a tenth of
/// what settled snow of 200 kg/m3 bears. Our choice: snow welds within moments when it is warm, and
/// nobody measured it for tumbling clods.
const WELD: f32 = 250.0;
/// A real lump is flawed and lands on one spot, so it goes at a lower speed than even snow would.
/// Our choice: a firm snowball breaks when it falls from the hip.
const FLAWED: f32 = 0.6;

#[derive(Clone, Copy, Debug)]
pub struct Lump {
    pub x: V3,
    pub v: V3,
    pub q: Q,
    pub w: V3,
    pub r: f32,
    pub kg: f32,
    pub shape: u8,
    pub tone: f32,
    pub hard: f32,
    pub rest: f32,
    pub age: f32,
    pub plate: f32, // flattening: 1 = lump, 0.3 = crust plate
    /// its own number for as long as it exists
    pub id: u32,
}
/// A piece about to break: where, how fast, how heavy, how big, how dense, which way it was hit, and
/// half its thickness when it is a plate.
#[derive(Debug)]
struct Broken {
    x: V3,
    v: V3,
    kg: f32,
    r: f32,
    rho: f32,
    n: V3,
    thick: Option<f32>,
}
#[derive(Clone, Copy, Debug)]
pub struct Grain {
    pub x: V3,
    pub v: V3,
    pub r: f32,
    pub kg: f32,
    pub life: f32,
    pub life0: f32,
    pub mist: bool,
}
impl Grain {
    /// Radius and opacity of airborne powder at its present age.
    pub fn puff(&self) -> (f32, f32) {
        let a = clamp(self.life / self.life0, 0.0, 1.0);
        (self.r, a * a * smooth(1.0, 0.9, a))
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Sphere {
    pub c: V3,
    pub r: f32,
    pub v: V3,
}
#[derive(Debug, Default)]
struct DebrisScratch {
    cut_r: Vec<f32>,
    stones: Vec<Stone>,
    /// Stone index for each lump in `Debris::l`, or `u32::MAX` for crumbs.
    felt: Vec<u32>,
    /// Indices into `Debris::l` of big lumps (`r >= cut`), in lockstep with `stones`.
    big_idx: Vec<u32>,
    born: Vec<Broken>,
}
#[derive(Debug)]
pub struct Debris {
    pub max_l: usize,
    pub max_g: usize,
    /// Every grain and puff of the browser version becomes this many smaller ones that share its mass.
    pub split: u32,
    /// radius of the smallest crumb a burst may leave as a solid piece
    pub crumb: f32,
    pub parallel: bool,
    /// sleeping lumps that may sink into the ground per step (see `Detail::settle`)
    pub settle: usize,
    pub l: Vec<Lump>,
    pub g: Vec<Grain>,
    pub rng: Rng,
    pub wind: V3,
    pub time: f32,
    pub spheres: Vec<Sphere>,
    pub breaks: u32,
    /// puffs in the air after the last step
    puffs: usize,
    /// temperature of the snow, and its water in percent of the volume
    pub celsius: f32,
    pub water: f32,
    /// what the pieces know of each other
    pile: Pile,
    next: u32,
    scratch: DebrisScratch,
}
/// Percent of water in snow at `t` degrees: none when it freezes, and the middle of what the
/// international classification calls wet (3 to 8) at its wettest.
pub fn water(t: f32) -> f32 {
    props(t).wet * 5.5
}
/// The ball that stands for a lump when it touches something: as high as a plate lies when flat.
#[inline(always)]
fn round(p: &Lump) -> f32 {
    if p.plate == 1.0 {
        p.r * 0.62
    } else {
        p.r * 0.62 * p.plate.dpowf(0.7)
    }
}
/// A ball does not know that a plate cannot stand on its edge, so tip it over to how it lies: not
/// quite flat, each one a little different.
fn topple(p: &mut Lump, dt: f32) {
    let up = v3(0.0, 1.0, 0.0);
    let a = qrot(p.q, up);
    let a = if a.y < 0.0 { a * -1.0 } else { a };
    let lies = (8.0 + 22.0 * ((p.id % 16) as f32 / 16.0)).to_radians();
    let c = a.cross(up);
    let lean = c.len();
    if lean > lies.dsin() {
        // slow off the edge, fast on the way down
        p.q = qspin(p.q, c.norm() * (1.5 + 7.0 * a.y.max(0.0)), dt);
    }
}
fn density(p: &Lump) -> f32 {
    p.kg / (4.18879 * p.r * p.r * p.r * p.plate).max(1e-9)
}
#[inline(always)]
fn bears_at(celsius: f32, water: f32, rho: f32, r: f32) -> f32 {
    let s = Stuff::snow(rho, celsius, water).strength;
    FLAWED * (s / rho.max(1.0)).sqrt() * (0.05 / r.max(0.006)).dpowf(0.33)
}
impl Debris {
    pub fn new(max_l: usize, max_g: usize, split: u32, crumb: f32, parallel: bool) -> Debris {
        Debris {
            max_l,
            max_g,
            split,
            crumb,
            parallel,
            settle: usize::MAX,
            l: Vec::with_capacity(max_l),
            g: Vec::with_capacity(max_g),
            rng: Rng(0x9e3779b9),
            wind: v3(0.5, 0.0, 0.2),
            time: 0.0,
            spheres: vec![],
            breaks: 0,
            puffs: 0,
            celsius: -3.0,
            water: 0.0,
            pile: Pile::new(Habit::default()),
            next: 0,
            scratch: DebrisScratch::default(),
        }
    }
    /// Number for number what the browser version does: pieces that pass through each other.
    fn as_in_browser(&self) -> bool {
        self.split <= 1
    }
    /// The speed at which a piece of radius `r` breaks: that at which its own weight in motion
    /// overcomes the measured strength of its snow, sqrt(strength / density). Big pieces carry more
    /// flaws and go first; that power is the one the browser version uses.
    fn bears(&self, rho: f32, r: f32) -> f32 {
        bears_at(self.celsius, self.water, rho, r)
    }
    pub fn mass(&self) -> f32 {
        self.l.iter().map(|l| l.kg).sum::<f32>() + self.g.iter().map(|g| g.kg).sum::<f32>()
    }
    pub fn lump(&mut self, x: V3, v: V3, r: f32, kg: f32, hard: f32, plate: f32) -> bool {
        if self.l.len() >= self.max_l {
            return false;
        }
        let rg = &mut self.rng;
        let q = qnorm([rg.s(), rg.s(), rg.s(), rg.s()]);
        let q = if plate < 0.8 {
            qnorm([rg.s() * 0.3, rg.s(), rg.s() * 0.3, 1.0])
        } else {
            q
        };
        let sp = v.len() * 1.2 + 1.0;
        let w = rg.dir() * (sp * rg.f() * (0.12 / (r + 0.03)).min(4.0));
        let shape = (rg.u() % SHAPES as u32) as u8;
        let tone = rg.f();
        self.l.push(Lump {
            x,
            v,
            q,
            w,
            r,
            kg,
            shape,
            tone,
            hard,
            rest: 0.0,
            age: 0.0,
            plate,
            id: self.next,
        });
        self.next = self.next.wrapping_add(1);
        true
    }
    pub fn grain(&mut self, x: V3, v: V3, r: f32, kg: f32, life: f32, mist: bool) -> bool {
        if self.g.len() >= self.max_g {
            return false;
        }
        self.g.push(Grain {
            x,
            v,
            r,
            kg,
            life,
            life0: life,
            mist,
        });
        true
    }
    /// Shatter `kg` of snow at x: sizes follow a power law, the rest becomes grains and powder.
    /// Packed or warm snow gives a few big pieces, cold loose snow mostly powder, and a harder blow
    /// smaller pieces. Unspawned mass is returned.
    pub fn burst(
        &mut self,
        x: V3,
        v: V3,
        kg: f32,
        r: f32,
        spread: f32,
        coh: f32,
        rho: f32,
        n: V3,
    ) -> f32 {
        self.crush(
            Broken {
                x,
                v,
                kg,
                r,
                rho,
                n,
                thick: None,
            },
            spread,
            coh,
        )
    }
    /// The solid pieces of a break, by the measured law of [`Stuff`]: a few big ones, more small
    /// ones, all from the same blow. Gives the mass they took; the rest is powder.
    fn pieces(&mut self, b: &Broken, spread: f32) -> f32 {
        let whole = (b.kg / b.rho * 0.2387).dcbrt();
        let hard = (b.v.len() + spread) / self.bears(b.rho, whole);
        let least = 4.18879 * self.crumb.powi(3) * b.rho / b.kg.max(1e-9);
        // cold packed snow cleaves into blocks, light or thawing snow comes off in rounded clumps
        let block = smooth(180.0, 320.0, b.rho) * (1.0 - 0.85 * smooth(-3.0, 0.0, self.celsius));
        let mut rng = Rng(self.rng.u() | 1);
        let (mut used, mut count) = (0.0, 0);
        Stuff::snow(b.rho, self.celsius, self.water).shatter(hard, least, &mut rng, |g, share| {
            count += 1;
            let kg = share * b.kg;
            // a piece of a slab is as thick as the slab, until it is smaller than that
            let ball = whole * share.dcbrt();
            let (rr, plate) = match b.thick {
                Some(t) if t < ball => {
                    let r = (kg / (4.18879 * b.rho * t)).sqrt();
                    (r, t / r)
                }
                _ => (ball, 1.0),
            };
            let d = g.dir();
            let d = if d.dot(b.n) < 0.0 {
                d - b.n * (d.dot(b.n) * 1.7)
            } else {
                d
            };
            // small pieces fly fastest
            let sp = spread * (0.25 + 0.9 * g.f()) * (0.03 / (rr + 0.012)).min(1.5).sqrt();
            let at = b.x + d * ((b.r - rr).max(0.0) * g.f().sqrt());
            let vel = b.v * (0.75 + 0.35 * g.f()) + d * sp;
            if count > PIECES || !self.lump(at, vel, rr, kg, 0.7 + 0.6 * g.f(), plate) {
                return false;
            }
            let k = if g.f() < block {
                ROUND + g.u() % (SHAPES as u32 - ROUND)
            } else {
                g.u() % ROUND
            };
            if let Some(l) = self.l.last_mut() {
                l.shape = k as u8;
            }
            used += kg;
            true
        });
        used
    }
    fn crush(&mut self, b: Broken, spread: f32, coh: f32) -> f32 {
        let Broken {
            x,
            v,
            kg,
            r,
            rho,
            n,
            ..
        } = b;
        let fine = if self.split > 1 {
            (self.split as f32).dcbrt().recip()
        } else {
            1.0
        };
        let mut left = kg;
        let lumps = kg * lerp(0.18, 0.74, coh);
        let mut used = 0.0;
        let vol = lumps / rho;
        let rmax = (vol * 0.2387).dcbrt() * lerp(0.42, 0.78, coh);
        if !self.as_in_browser() {
            used = self.pieces(&b, spread);
        }
        for _ in 0..if self.as_in_browser() { 160 } else { 0 } {
            if used >= lumps || rmax < self.crumb * 0.857_142_9 {
                break;
            }
            // N(>r) ~ r^-2.4 between 6 mm and rmax
            let u = self.rng.f();
            let (a, b) = (self.crumb.min(rmax * 0.9).dpowf(-1.35), rmax.dpowf(-1.35));
            let rr = (a + (b - a) * u).dpowf(-1.0 / 1.35);
            let m = (4.18879 * rr * rr * rr * rho).min(lumps - used + 1e-6);
            let d = self.rng.dir();
            let d = if d.dot(n) < 0.0 {
                d - n * (d.dot(n) * 1.7)
            } else {
                d
            };
            let p = x + d * (r * self.rng.f().sqrt());
            let sp = spread * (0.25 + 0.9 * self.rng.f()) * (0.03 / (rr + 0.012)).min(1.5).sqrt();
            let hard = lerp(0.4, 1.0, coh) * (0.6 + 0.8 * self.rng.f());
            let vel = v * (0.75 + 0.35 * self.rng.f()) + d * sp;
            if !self.lump(p, vel, rr, m, hard, 1.0) {
                break;
            }
            used += m;
        }
        left -= used;
        let ng = ((left / kg.max(1e-6))
            * lerp(420.0, 200.0, coh)
            * (kg / 0.25).clamp(0.12, if self.as_in_browser() { 2.5 } else { 8.0 }))
            as i32
            * self.split as i32;
        if ng > 0 {
            let m = left / ng as f32;
            let mut ok = 0;
            for _ in 0..ng {
                let d = self.rng.dir();
                let d = if d.dot(n) < 0.0 {
                    d - n * (d.dot(n) * 1.8)
                } else {
                    d
                };
                let sp = spread * (0.3 + 1.5 * self.rng.f() * self.rng.f());
                let p = x + d * (r * self.rng.f());
                let rr = (0.0016 + 0.0045 * self.rng.f() * self.rng.f()) * fine;
                let vel = v * (0.6 + 0.4 * self.rng.f()) + d * sp;
                if self.grain(p, vel, rr, m, 6.0, false) {
                    ok += 1;
                }
            }
            left -= m * ok as f32;
        }
        let nm = if self.puffs > 3500 {
            0
        } else {
            (lerp(20.0, 6.0, coh) * (kg / 0.25).clamp(0.12, 2.0)) as i32
        };
        for _ in 0..nm {
            let d = self.rng.dir();
            let p = x + d * (r * self.rng.f());
            let life = 0.7 + 1.6 * self.rng.f();
            let rr = r * (0.5 + 0.8 * self.rng.f());
            let vel = v * 0.35 + d * (spread * 0.5) + n * (spread * 0.25);
            self.grain(p, vel, rr, 0.0, life, true);
        }
        left.max(0.0)
    }
    /// The radius from which pieces lean on each other during this step.
    fn cut(&mut self) -> f32 {
        if self.l.len() <= LEAN {
            return CRUMB;
        }
        let r = &mut self.scratch.cut_r;
        r.clear();
        r.extend(self.l.iter().map(|p| p.r).filter(|&rad| rad >= CRUMB));
        if r.len() <= LEAN {
            return CRUMB;
        }
        *r.select_nth_unstable_by(LEAN, |a, b| b.total_cmp(a)).1
    }
    /// Move the pieces from radius `cut` up: they grip, roll and lie on each other, on the snow and on what is built.
    fn lean(
        &mut self,
        dt: f32,
        field: &mut Field,
        world: &World,
        spheres: &[Sphere],
        cut: f32,
        born: &mut Vec<Broken>,
    ) {
        let has = !world.bricks.is_empty();
        let crowded = self.l.len() > self.max_l * 3 / 4;
        let now = props(field.temp);
        // how steep the grains of this snow hold is measured, and clods of it slide no better
        self.pile.habit.grip = now.repose_tan;
        let stick = WELD * now.cohesion;
        let doze = self.pile.habit.doze;
        let stones = &mut self.scratch.stones;
        let felt = &mut self.scratch.felt;
        let big_idx = &mut self.scratch.big_idx;
        stones.clear();
        big_idx.clear();
        felt.clear();
        felt.resize(self.l.len(), u32::MAX);
        for (idx, p) in self.l.iter_mut().enumerate() {
            if p.r >= cut {
                p.age += dt;
                for b in spheres {
                    if p.rest >= doze && (p.x - b.c).len() < b.r + p.r * 0.7 && b.v.dot(b.v) > 0.05 {
                        p.rest = 0.0;
                        p.v = b.v * 1.1 + (p.x - b.c).norm() * 0.5 + v3(0.0, 0.5, 0.0);
                    }
                }
                // drag: light lumps are slowed noticeably, heavy ones hardly
                let k = 0.36 * 1.25 * 0.5 / (density(p) * p.r).max(0.4);
                let si = stones.len() as u32;
                felt[idx] = si;
                big_idx.push(idx as u32);
                stones.push(Stone {
                    id: p.id,
                    x: p.x,
                    v: p.v * (1.0 / (1.0 + k * p.v.len() * dt)),
                    w: p.w,
                    r: round(p),
                    kg: p.kg.max(1e-6),
                    still: p.rest,
                    stick,
                    ..Stone::default()
                });
            }
        }
        let land = &*field;
        self.pile.step(stones, dt, |s, reach, out| {
            let mut add = |key, n: V3, at, v| {
                if (s.x - at).dot(n) < reach {
                    out.push(Plane { key, n, at, v });
                }
            };
            let at = v3(s.x.x, land.surf(s.x.x, s.x.z), s.x.z);
            if s.x.y - at.y < reach * 3.0 {
                add(0, land.normal(s.x.x, s.x.z, 0.04), at, V3::default());
            }
            if has {
                let d = world.sample(s.x);
                // `FAR` only says that nothing is near
                if d < reach && d < FAR * 0.999 {
                    let n = world.grad(s.x);
                    add(1, n, s.x - n * d, V3::default());
                }
            }
            for (key, b) in (2..=u8::MAX).zip(spheres) {
                let n = (s.x - b.c).norm();
                add(key, n, b.c + n * b.r, b.v);
            }
        });
        if stones.is_empty() {
            return;
        }
        for (&idx, s) in big_idx.iter().zip(stones.iter()) {
            let p = &mut self.l[idx as usize];
            let slept = p.rest >= doze && s.still >= doze;
            (p.x, p.v, p.w) = (s.x, s.v, s.w);
            p.rest = if slept { p.rest + dt } else { s.still };
            p.q = qspin(p.q, p.w, dt);
            if p.plate < 0.75 && (s.touched || slept) {
                topple(p, dt);
            }
        }
        let (celsius, water_pct, crumb, settle) = (self.celsius, self.water, self.crumb, self.settle);
        let (mut i, mut sunk) = (0, 0);
        while i < self.l.len() {
            let si = felt[i];
            if si == u32::MAX {
                i += 1;
                continue;
            }
            let p = self.l[i];
            let blow = stones[si as usize].hit;
            let hit = blow.len();
            if hit > 1.2 && p.kg > 0.02 && p.x.y - round(&p) * 1.5 < field.surf(p.x.x, p.x.z) {
                let rho = density(&p);
                field.apply_contact(&foreplay_ground::GroundContact {
                    flat: 0.6,
                    ..foreplay_ground::GroundContact::paw(
                        [p.x.x, p.x.z],
                        0.0,
                        p.r * 1.1,
                        2.0 + hit * hit * rho * 0.0006,
                    )
                });
            }
            let due = p.rest > if crowded { 1.5 } else { 45.0 } && sunk < settle;
            if hit > 0.0 && p.age > 0.03 && p.r > crumb {
                let rho = density(&p);
                if hit > bears_at(celsius, water_pct, rho, p.r) * p.hard {
                    let n = blow.norm();
                    self.breaks += 1;
                    born.push(Broken {
                        x: p.x + n * (round(&p) * 0.3),
                        v: p.v + n * 0.2,
                        kg: p.kg,
                        r: p.r,
                        rho,
                        n,
                        thick: (p.plate < 0.8).then_some(p.r * p.plate),
                    });
                    self.l.swap_remove(i);
                    felt.swap_remove(i);
                    continue;
                }
            }
            if due || (p.rest > doze && !field.g.inside(p.x.x, p.x.z)) {
                sunk += 1;
                let rho = density(&p);
                let r = p.r * 0.55;
                field.deposit(
                    p.x.x,
                    p.x.z,
                    p.kg,
                    r,
                    r,
                    0.0,
                    clamp(rho, 80.0, 500.0),
                    0.85,
                    0.0,
                );
            } else if p.x.y < -30.0 || (p.age > 60.0 && p.rest < doze) {
                field.lost += p.kg as f64;
            } else {
                i += 1;
                continue;
            }
            self.l.swap_remove(i);
            felt.swap_remove(i);
        }
    }
    #[inline(never)]
    pub fn step(&mut self, dt: f32, field: &mut Field, world: &World) {
        self.time += dt;
        let coh = props(field.temp).cohesion;
        let has = !world.bricks.is_empty();
        (self.celsius, self.water) = (field.temp, water(field.temp));
        let mut born = std::mem::take(&mut self.scratch.born);
        born.clear();
        let spheres = std::mem::take(&mut self.spheres);
        let mut i = 0;
        let crowded = self.l.len() > self.max_l * 3 / 4;
        let mut sunk = 0;
        let old = self.as_in_browser();
        let cut = if old { f32::INFINITY } else { self.cut() };
        if !old {
            self.lean(dt, field, world, &spheres, cut, &mut born);
        }
        while i < self.l.len() {
            let mut p = self.l[i];
            if p.r >= cut {
                i += 1;
                continue;
            }
            p.age += dt;
            let asleep = p.rest > 0.4;
            if asleep {
                p.rest += dt;
                // the ground may have been dug away, or a boot may arrive
                let s = field.surf(p.x.x, p.x.z);
                let mut wake = s < p.x.y - p.r * 1.6 - 0.02
                    && !(has && world.sample(p.x) < (p.r * 1.5).min(FAR * 0.999));
                for s in &spheres {
                    if (p.x - s.c).len() < s.r + p.r * 0.7 && s.v.dot(s.v) > 0.05 {
                        wake = true;
                        p.v = s.v * 1.1 + (p.x - s.c).norm() * 0.5 + v3(0.0, 0.5, 0.0);
                    }
                }
                if wake {
                    p.rest = 0.0;
                    self.l[i] = p;
                    i += 1;
                    continue;
                }
                let due = p.rest > if crowded { 1.5 } else { 45.0 } && sunk < self.settle;
                if due || !field.g.inside(p.x.x, p.x.z) {
                    sunk += 1;
                    let rho = p.kg / (4.18879 * p.r * p.r * p.r * p.plate).max(1e-9);
                    field.deposit(
                        p.x.x,
                        p.x.z,
                        p.kg,
                        p.r * 0.55,
                        p.r * 0.55,
                        0.0,
                        clamp(rho, 80.0, 500.0),
                        0.85,
                        0.0,
                    );
                    self.l.swap_remove(i);
                    continue;
                }
                self.l[i] = p;
                i += 1;
                continue;
            }
            p.v.y -= 9.81 * dt;
            // drag: light lumps are slowed noticeably, heavy ones hardly
            let rho = p.kg / (4.18879 * p.r * p.r * p.r * p.plate).max(1e-9);
            let k = 0.36 * 1.25 * 0.5 / (rho * p.r).max(0.4);
            let sp = p.v.len();
            p.v = p.v * (1.0 / (1.0 + k * sp * dt));
            p.x += p.v * dt;
            p.q = qspin(p.q, p.w, dt);
            let mut contact = false;
            let mut hit = 0.0f32;
            let mut hn = v3(0.0, 1.0, 0.0);
            let rr = p.r * 0.62 * lerp(0.6, 1.0, p.plate);
            let s = field.surf(p.x.x, p.x.z);
            if p.x.y - rr < s {
                let n = field.normal(p.x.x, p.x.z, 0.04);
                let vn = p.v.dot(n);
                p.x.y = s + rr;
                if vn < 0.0 {
                    hit = -vn;
                    hn = n;
                    let t = p.v - n * vn;
                    let grip = (0.5 * hit + 9.81 * dt * 0.75 / 1.0) / t.len().max(1e-4);
                    p.v = t * (1.0 - grip.min(1.0)) + n * (hit * 0.06);
                    // roll instead of slide
                    p.w = n.cross(p.v) * (1.0 / p.r.max(0.01)) * 0.7;
                }
                contact = true;
                if hit > 1.2 && p.kg > 0.02 {
                    field.apply_contact(&foreplay_ground::GroundContact {
                        flat: 0.6,
                        ..foreplay_ground::GroundContact::paw(
                            [p.x.x, p.x.z],
                            0.0,
                            p.r * 1.1,
                            2.0 + hit * hit * rho * 0.0006,
                        )
                    });
                }
            }
            if has {
                let d = world.sample(p.x);
                // `FAR` only says that nothing is near: a lump bigger than that would hang in the air
                if d < rr && d < FAR * 0.999 {
                    let n = world.grad(p.x);
                    p.x += n * (rr - d);
                    let vn = p.v.dot(n);
                    if vn < 0.0 {
                        hit = hit.max(-vn);
                        hn = n;
                        let t = p.v - n * vn;
                        p.v = t * 0.7 + n * (-vn * 0.08);
                        p.w = n.cross(p.v) * (0.7 / p.r.max(0.01));
                    }
                    contact = true;
                }
            }
            for s in &spheres {
                let d = p.x - s.c;
                let l = d.len();
                if l < s.r + rr {
                    let n = d.norm();
                    p.x = s.c + n * (s.r + rr);
                    let vn = (p.v - s.v).dot(n);
                    if vn < 0.0 {
                        hit = hit.max(-vn * 0.8);
                        hn = n;
                        p.v = p.v - n * (vn * 1.1);
                    }
                }
            }
            // break? big lumps carry more flaws, so they go first
            if hit > 0.0 && p.age > 0.03 {
                let vcrit = (1.3 + 3.4 * p.hard * coh) * (0.05 / p.r.max(0.006)).dpowf(0.33);
                if hit > vcrit {
                    self.breaks += 1;
                    born.push(Broken {
                        x: p.x + hn * rr * 0.3,
                        v: p.v + hn * 0.2,
                        kg: p.kg,
                        r: p.r,
                        rho,
                        n: hn,
                        thick: None,
                    });
                    self.l.swap_remove(i);
                    continue;
                }
            }
            let slow = p.v.dot(p.v) < 0.02;
            p.rest = if contact && slow { p.rest + dt } else { 0.0 };
            if contact {
                p.w = p.w * (1.0 - 4.0 * dt).max(0.0);
            }
            if p.x.y < -30.0 || p.age > 60.0 {
                field.lost += p.kg as f64;
                self.l.swap_remove(i);
                continue;
            }
            self.l[i] = p;
            i += 1;
        }
        for b in born.drain(..) {
            let Broken { x, r, .. } = b;
            let sp = 0.35 + 0.35 * b.v.len();
            let part = Broken {
                v: b.v * 0.6,
                r: r * 0.8,
                rho: clamp(b.rho, 80.0, 600.0),
                ..b
            };
            let left = self.crush(part, sp, coh * 0.92);
            if left > 0.0 {
                field.deposit(x.x, x.z, left, r, r, 0.0, 200.0, 1.0, 0.5);
            }
        }
        self.scratch.born = born;
        self.spheres = spheres;
        // grains
        let t = self.time;
        let wind = self.wind;
        let fly = |g: &mut Grain, field: &Field| -> bool {
            g.life -= dt;
            let vt = if g.mist { 0.18 } else { 1.0 + 420.0 * g.r };
            let k = 9.81 / vt;
            let c = if g.mist { 1.1 } else { 0.25 };
            let tw = if !g.mist {
                v3(0.0, 0.0, 0.0) // heavy enough to ignore the eddies
            } else {
                v3(
                    vn3(v3(g.x.y * 1.7, g.x.z * 1.7, t * 0.7)) * c,
                    vn3(v3(g.x.z * 1.7 + 9.0, g.x.x * 1.7, t * 0.7)) * c * 0.6,
                    vn3(v3(g.x.x * 1.7 + 4.0, g.x.y * 1.7, t * 0.7)) * c,
                )
            };
            let air = wind + tw;
            let e = 1.0 / (1.0 + k * dt);
            g.v = v3(
                (g.v.x + k * dt * air.x) * e,
                (g.v.y - 9.81 * dt + k * dt * air.y) * e,
                (g.v.z + k * dt * air.z) * e,
            );
            g.x += g.v * dt;
            if g.mist {
                let s = field.surf(g.x.x, g.x.z);
                g.r += dt * 0.16;
                if g.x.y < s + 0.03 {
                    g.x.y = s + 0.03;
                    g.v.y = g.v.y.abs() * 0.2;
                }
                g.life <= 0.0
            } else {
                g.life <= 0.0
                    || g.x.y < field.surf(g.x.x, g.x.z)
                    || (has && world.sample(g.x) < 0.0)
            }
        };
        // Over many cores every grain flies first and the ones that landed are booked afterwards, in order.
        let many = self.parallel && self.g.len() > 2000;
        if many {
            let f = &*field;
            slices(true, &mut self.g, 1024, |_, gs| {
                for g in gs {
                    if fly(g, f) {
                        g.life = f32::NEG_INFINITY;
                    }
                }
            });
        }
        let mut i = 0;
        while i < self.g.len() {
            let dead = if many {
                self.g[i].life == f32::NEG_INFINITY
            } else {
                fly(&mut self.g[i], field)
            };
            if !dead {
                i += 1;
                continue;
            }
            let g = self.g.swap_remove(i);
            if g.kg <= 0.0 {
                continue;
            }
            if field.g.inside(g.x.x, g.x.z) {
                let i = ((g.x.x + field.g.half) / field.g.cell) as usize;
                let j = ((g.x.z + field.g.half) / field.g.cell) as usize;
                let q = j * field.g.gn + i;
                let dh = g.kg / (190.0 * field.g.area);
                if !old && dh > field.g.cell * 0.4 {
                    // more than one cell can take without standing up as a spike
                    let r = 0.8 * (g.kg / 190.0).dcbrt();
                    field.deposit(g.x.x, g.x.z, g.kg, r, r, 0.0, 190.0, 0.9, 0.3);
                    continue;
                }
                let h = field.h[q];
                field.rho[q] = (h * field.rho[q] + dh * 190.0) / (h + dh);
                field.h[q] = h + dh;
                field.loose[q] = (field.loose[q] + 0.3).min(1.0);
                field.touch(i, j);
            } else {
                field.lost += g.kg as f64;
            }
        }
        self.puffs = self.g.iter().filter(|g| g.mist).count();
    }
}

#[cfg(test)]
mod w12b_debris_tests {
    use super::*;
    use crate::{Detail, Snow};
    use std::hint::black_box;
    use std::time::Instant;

    /// Exact B0 baseline `cut` + `lean` + `step` (fresh heap Vecs every tick, unconditional powf/surf)
    /// for apples-to-apples `--release` racing and bit-exact parity verification.
    impl Debris {
        fn cut_b0(&self) -> f32 {
            let mut r: Vec<f32> = self.l.iter().map(|p| p.r).filter(|r| *r >= CRUMB).collect();
            if r.len() <= LEAN {
                return CRUMB;
            }
            *r.select_nth_unstable_by(LEAN, |a, b| b.total_cmp(a)).1
        }
        fn lean_b0(
            &mut self,
            dt: f32,
            field: &mut Field,
            world: &World,
            spheres: &[Sphere],
            cut: f32,
            born: &mut Vec<Broken>,
        ) {
            let has = !world.bricks.is_empty();
            let crowded = self.l.len() > self.max_l * 3 / 4;
            let now = props(field.temp);
            self.pile.habit.grip = now.repose_tan;
            let stick = WELD * now.cohesion;
            let doze = self.pile.habit.doze;
            let mut stones: Vec<Stone> = Vec::with_capacity(self.l.len());
            for p in self.l.iter_mut().filter(|p| p.r >= cut) {
                p.age += dt;
                for b in spheres {
                    if p.rest >= doze && (p.x - b.c).len() < b.r + p.r * 0.7 && b.v.dot(b.v) > 0.05 {
                        p.rest = 0.0;
                        p.v = b.v * 1.1 + (p.x - b.c).norm() * 0.5 + v3(0.0, 0.5, 0.0);
                    }
                }
                let k = 0.36 * 1.25 * 0.5 / (density(p) * p.r).max(0.4);
                stones.push(Stone {
                    id: p.id,
                    x: p.x,
                    v: p.v * (1.0 / (1.0 + k * p.v.len() * dt)),
                    w: p.w,
                    r: p.r * 0.62 * p.plate.dpowf(0.7),
                    kg: p.kg.max(1e-6),
                    still: p.rest,
                    stick,
                    ..Stone::default()
                });
            }
            let land = &*field;
            self.pile.step(&mut stones, dt, |s, reach, out| {
                let mut add = |key, n: V3, at, v| {
                    if (s.x - at).dot(n) < reach {
                        out.push(Plane { key, n, at, v });
                    }
                };
                let at = v3(s.x.x, land.surf(s.x.x, s.x.z), s.x.z);
                if s.x.y - at.y < reach * 3.0 {
                    add(0, land.normal(s.x.x, s.x.z, 0.04), at, V3::default());
                }
                if has {
                    let d = world.sample(s.x);
                    if d < reach && d < FAR * 0.999 {
                        let n = world.grad(s.x);
                        add(1, n, s.x - n * d, V3::default());
                    }
                }
                for (key, b) in (2..=u8::MAX).zip(spheres) {
                    let n = (s.x - b.c).norm();
                    add(key, n, b.c + n * b.r, b.v);
                }
            });
            let mut felt: Vec<Option<V3>> = vec![None; self.l.len()];
            let big = self.l.iter_mut().zip(&mut felt).filter(|(p, _)| p.r >= cut);
            for ((p, f), s) in big.zip(&stones) {
                *f = Some(s.hit);
                let slept = p.rest >= doze && s.still >= doze;
                (p.x, p.v, p.w) = (s.x, s.v, s.w);
                p.rest = if slept { p.rest + dt } else { s.still };
                p.q = qspin(p.q, p.w, dt);
                if p.plate < 0.75 && (s.touched || slept) {
                    topple(p, dt);
                }
            }
            let (mut i, mut sunk) = (0, 0);
            while i < self.l.len() {
                let (p, Some(blow)) = (self.l[i], felt[i]) else {
                    i += 1;
                    continue;
                };
                let (rho, hit) = (density(&p), blow.len());
                let n = if hit > 0.0 {
                    blow.norm()
                } else {
                    v3(0.0, 1.0, 0.0)
                };
                let low = p.x.y - (p.r * 0.62 * p.plate.dpowf(0.7)) * 1.5 < field.surf(p.x.x, p.x.z);
                if low && hit > 1.2 && p.kg > 0.02 {
                    field.apply_contact(&foreplay_ground::GroundContact {
                        flat: 0.6,
                        ..foreplay_ground::GroundContact::paw(
                            [p.x.x, p.x.z],
                            0.0,
                            p.r * 1.1,
                            2.0 + hit * hit * rho * 0.0006,
                        )
                    });
                }
                let due = p.rest > if crowded { 1.5 } else { 45.0 } && sunk < self.settle;
                if hit > self.bears(rho, p.r) * p.hard && p.age > 0.03 && p.r > self.crumb {
                    self.breaks += 1;
                    born.push(Broken {
                        x: p.x + n * ((p.r * 0.62 * p.plate.dpowf(0.7)) * 0.3),
                        v: p.v + n * 0.2,
                        kg: p.kg,
                        r: p.r,
                        rho,
                        n,
                        thick: (p.plate < 0.8).then_some(p.r * p.plate),
                    });
                } else if due || (p.rest > doze && !field.g.inside(p.x.x, p.x.z)) {
                    sunk += 1;
                    let r = p.r * 0.55;
                    field.deposit(p.x.x, p.x.z, p.kg, r, r, 0.0, clamp(rho, 80.0, 500.0), 0.85, 0.0);
                } else if p.x.y < -30.0 || (p.age > 60.0 && p.rest < doze) {
                    field.lost += p.kg as f64;
                } else {
                    i += 1;
                    continue;
                }
                self.l.swap_remove(i);
                felt.swap_remove(i);
            }
        }
        #[inline(never)]
        fn step_b0(&mut self, dt: f32, field: &mut Field, world: &World) {
            self.time += dt;
            let coh = props(field.temp).cohesion;
            let has = !world.bricks.is_empty();
            (self.celsius, self.water) = (field.temp, water(field.temp));
            let mut born: Vec<Broken> = vec![];
            let spheres = std::mem::take(&mut self.spheres);
            let mut i = 0;
            let crowded = self.l.len() > self.max_l * 3 / 4;
            let mut sunk = 0;
            let old = self.as_in_browser();
            let cut = if old { f32::INFINITY } else { self.cut_b0() };
            if !old {
                self.lean_b0(dt, field, world, &spheres, cut, &mut born);
            }
            while i < self.l.len() {
                let mut p = self.l[i];
                if p.r >= cut {
                    i += 1;
                    continue;
                }
                p.age += dt;
                let asleep = p.rest > 0.4;
                if asleep {
                    p.rest += dt;
                    let s = field.surf(p.x.x, p.x.z);
                    let mut wake = s < p.x.y - p.r * 1.6 - 0.02
                        && !(has && world.sample(p.x) < (p.r * 1.5).min(FAR * 0.999));
                    for s in &spheres {
                        if (p.x - s.c).len() < s.r + p.r * 0.7 && s.v.dot(s.v) > 0.05 {
                            wake = true;
                            p.v = s.v * 1.1 + (p.x - s.c).norm() * 0.5 + v3(0.0, 0.5, 0.0);
                        }
                    }
                    if wake {
                        p.rest = 0.0;
                        self.l[i] = p;
                        i += 1;
                        continue;
                    }
                    let due = p.rest > if crowded { 1.5 } else { 45.0 } && sunk < self.settle;
                    if due || !field.g.inside(p.x.x, p.x.z) {
                        sunk += 1;
                        let rho = p.kg / (4.18879 * p.r * p.r * p.r * p.plate).max(1e-9);
                        field.deposit(p.x.x, p.x.z, p.kg, p.r * 0.55, p.r * 0.55, 0.0, clamp(rho, 80.0, 500.0), 0.85, 0.0);
                        self.l.swap_remove(i);
                        continue;
                    }
                    self.l[i] = p;
                    i += 1;
                    continue;
                }
                p.v.y -= 9.81 * dt;
                let rho = p.kg / (4.18879 * p.r * p.r * p.r * p.plate).max(1e-9);
                let k = 0.36 * 1.25 * 0.5 / (rho * p.r).max(0.4);
                let sp = p.v.len();
                p.v = p.v * (1.0 / (1.0 + k * sp * dt));
                p.x += p.v * dt;
                p.q = qspin(p.q, p.w, dt);
                let mut contact = false;
                let mut hit = 0.0f32;
                let mut hn = v3(0.0, 1.0, 0.0);
                let rr = p.r * 0.62 * lerp(0.6, 1.0, p.plate);
                let s = field.surf(p.x.x, p.x.z);
                if p.x.y - rr < s {
                    let n = field.normal(p.x.x, p.x.z, 0.04);
                    let vn = p.v.dot(n);
                    p.x.y = s + rr;
                    if vn < 0.0 {
                        hit = -vn;
                        hn = n;
                        let t = p.v - n * vn;
                        let grip = (0.5 * hit + 9.81 * dt * 0.75 / 1.0) / t.len().max(1e-4);
                        p.v = t * (1.0 - grip.min(1.0)) + n * (hit * 0.06);
                        p.w = n.cross(p.v) * (1.0 / p.r.max(0.01)) * 0.7;
                    }
                    contact = true;
                    if hit > 1.2 && p.kg > 0.02 {
                        field.apply_contact(&foreplay_ground::GroundContact {
                            flat: 0.6,
                            ..foreplay_ground::GroundContact::paw([p.x.x, p.x.z], 0.0, p.r * 1.1, 2.0 + hit * hit * rho * 0.0006)
                        });
                    }
                }
                if has {
                    let d = world.sample(p.x);
                    if d < rr && d < FAR * 0.999 {
                        let n = world.grad(p.x);
                        p.x += n * (rr - d);
                        let vn = p.v.dot(n);
                        if vn < 0.0 {
                            hit = hit.max(-vn);
                            hn = n;
                            let t = p.v - n * vn;
                            p.v = t * 0.7 + n * (-vn * 0.08);
                            p.w = n.cross(p.v) * (0.7 / p.r.max(0.01));
                        }
                        contact = true;
                    }
                }
                for s in &spheres {
                    let d = p.x - s.c;
                    let l = d.len();
                    if l < s.r + rr {
                        let n = d.norm();
                        p.x = s.c + n * (s.r + rr);
                        let vn = (p.v - s.v).dot(n);
                        if vn < 0.0 {
                            hit = hit.max(-vn * 0.8);
                            hn = n;
                            p.v = p.v - n * (vn * 1.1);
                        }
                    }
                }
                let vcrit = (1.3 + 3.4 * p.hard * coh) * (0.05 / p.r.max(0.006)).dpowf(0.33);
                if hit > vcrit && p.age > 0.03 {
                    self.breaks += 1;
                    born.push(Broken {
                        x: p.x + hn * rr * 0.3,
                        v: p.v + hn * 0.2,
                        kg: p.kg,
                        r: p.r,
                        rho,
                        n: hn,
                        thick: None,
                    });
                    self.l.swap_remove(i);
                    continue;
                }
                let slow = p.v.dot(p.v) < 0.02;
                p.rest = if contact && slow { p.rest + dt } else { 0.0 };
                if contact {
                    p.w = p.w * (1.0 - 4.0 * dt).max(0.0);
                }
                if p.x.y < -30.0 || p.age > 60.0 {
                    field.lost += p.kg as f64;
                    self.l.swap_remove(i);
                    continue;
                }
                self.l[i] = p;
                i += 1;
            }
            for b in born {
                let Broken { x, r, .. } = b;
                let sp = 0.35 + 0.35 * b.v.len();
                let part = Broken {
                    v: b.v * 0.6,
                    r: r * 0.8,
                    rho: clamp(b.rho, 80.0, 600.0),
                    ..b
                };
                let left = self.crush(part, sp, coh * 0.92);
                if left > 0.0 {
                    field.deposit(x.x, x.z, left, r, r, 0.0, 200.0, 1.0, 0.5);
                }
            }
            self.spheres = spheres;
            let t = self.time;
            let wind = self.wind;
            let fly = |g: &mut Grain, field: &Field| -> bool {
                g.life -= dt;
                let vt = if g.mist { 0.18 } else { 1.0 + 420.0 * g.r };
                let k = 9.81 / vt;
                let c = if g.mist { 1.1 } else { 0.25 };
                let tw = if !g.mist {
                    v3(0.0, 0.0, 0.0)
                } else {
                    v3(
                        vn3(v3(g.x.y * 1.7, g.x.z * 1.7, t * 0.7)) * c,
                        vn3(v3(g.x.z * 1.7 + 9.0, g.x.x * 1.7, t * 0.7)) * c * 0.6,
                        vn3(v3(g.x.x * 1.7 + 4.0, g.x.y * 1.7, t * 0.7)) * c,
                    )
                };
                let air = wind + tw;
                let e = 1.0 / (1.0 + k * dt);
                g.v = v3(
                    (g.v.x + k * dt * air.x) * e,
                    (g.v.y - 9.81 * dt + k * dt * air.y) * e,
                    (g.v.z + k * dt * air.z) * e,
                );
                g.x += g.v * dt;
                let s = field.surf(g.x.x, g.x.z);
                if g.mist {
                    g.r += dt * 0.16;
                    if g.x.y < s + 0.03 {
                        g.x.y = s + 0.03;
                        g.v.y = g.v.y.abs() * 0.2;
                    }
                    g.life <= 0.0
                } else {
                    g.life <= 0.0 || g.x.y < s || (has && world.sample(g.x) < 0.0)
                }
            };
            let many = self.parallel && self.g.len() > 2000;
            if many {
                let f = &*field;
                slices(true, &mut self.g, 1024, |_, gs| {
                    for g in gs {
                        if fly(g, f) {
                            g.life = f32::NEG_INFINITY;
                        }
                    }
                });
            }
            let mut i = 0;
            while i < self.g.len() {
                let dead = if many {
                    self.g[i].life == f32::NEG_INFINITY
                } else {
                    fly(&mut self.g[i], field)
                };
                if !dead {
                    i += 1;
                    continue;
                }
                let g = self.g.swap_remove(i);
                if g.kg <= 0.0 {
                    continue;
                }
                if field.g.inside(g.x.x, g.x.z) {
                    let i = ((g.x.x + field.g.half) / field.g.cell) as usize;
                    let j = ((g.x.z + field.g.half) / field.g.cell) as usize;
                    let q = j * field.g.gn + i;
                    let dh = g.kg / (190.0 * field.g.area);
                    if !old && dh > field.g.cell * 0.4 {
                        let r = 0.8 * (g.kg / 190.0).dcbrt();
                        field.deposit(g.x.x, g.x.z, g.kg, r, r, 0.0, 190.0, 0.9, 0.3);
                        continue;
                    }
                    let h = field.h[q];
                    field.rho[q] = (h * field.rho[q] + dh * 190.0) / (h + dh);
                    field.h[q] = h + dh;
                    field.loose[q] = (field.loose[q] + 0.3).min(1.0);
                    field.touch(i, j);
                } else {
                    field.lost += g.kg as f64;
                }
            }
            self.puffs = self.g.iter().filter(|g| g.mist).count();
        }
    }

    fn make_steady_scene() -> Snow {
        let mut s = Snow::new(Detail::FINE);
        s.reset(-4.0);
        let mut rng = Rng(0x9876_5432);
        for k in 0..2400 {
            let r = if k < 1400 {
                0.012 + 0.025 * rng.f()
            } else {
                0.004 + 0.003 * rng.f()
            };
            let gx = rng.s() * 3.0;
            let gz = 4.0 + rng.s() * 3.0;
            let x = v3(gx, s.f.surf(gx, gz) + r * 0.65, gz);
            let plate = if k % 5 == 0 { 0.45 } else { 1.0 };
            let kg = 4.18879 * r * r * r * plate * 280.0;
            s.d.lump(x, v3(rng.s() * 0.2, 0.0, rng.s() * 0.2), r, kg, 1.0, plate);
        }
        for k in 0..1800 {
            let gx = rng.s() * 3.0;
            let gz = 4.0 + rng.s() * 3.0;
            s.d.grain(
                v3(gx, s.f.surf(gx, gz) + 0.5 + rng.f(), gz),
                v3(rng.s() * 0.5, rng.f() * 0.5, rng.s() * 0.5),
                0.003,
                0.0001,
                1.5,
                k % 6 == 0,
            );
        }
        s
    }

    fn make_burst_scene() -> Snow {
        let mut s = Snow::new(Detail::FINE);
        s.reset(-4.0);
        let mut rng = Rng(0x1234_5678);
        for k in 0..1800 {
            let r = if k < 1350 {
                0.012 + 0.035 * rng.f()
            } else {
                0.004 + 0.003 * rng.f()
            };
            let x = v3(
                rng.s() * 2.5,
                s.f.surf(0.0, 4.0) + 0.08 + rng.f() * 0.8,
                4.0 + rng.s() * 2.5,
            );
            let v = v3(rng.s() * 0.8, rng.s() * 0.5, rng.s() * 0.8);
            let plate = if k % 5 == 0 { 0.45 } else { 1.0 };
            let kg = 4.18879 * r * r * r * plate * 280.0;
            s.d.lump(x, v, r, kg, 0.8, plate);
        }
        for k in 0..2500 {
            let x = v3(
                rng.s() * 2.5,
                s.f.surf(0.0, 4.0) + 0.2 + rng.f() * 1.2,
                4.0 + rng.s() * 2.5,
            );
            let v = v3(rng.s() * 1.2, rng.f() * 1.0, rng.s() * 1.2);
            s.d.grain(x, v, 0.003, 0.0001, 2.0, k % 6 == 0);
        }
        s
    }

    fn assert_debris_exact(a: &Snow, b: &Snow) {
        assert_eq!(a.d.breaks, b.d.breaks);
        assert_eq!(a.d.l.len(), b.d.l.len());
        assert_eq!(a.d.g.len(), b.d.g.len());
        assert_eq!(a.f.lost.to_bits(), b.f.lost.to_bits());
        for (la, lb) in a.d.l.iter().zip(&b.d.l) {
            assert_eq!(la.id, lb.id);
            assert_eq!(la.x.x.to_bits(), lb.x.x.to_bits());
            assert_eq!(la.x.y.to_bits(), lb.x.y.to_bits());
            assert_eq!(la.x.z.to_bits(), lb.x.z.to_bits());
            assert_eq!(la.v.x.to_bits(), lb.v.x.to_bits());
            assert_eq!(la.v.y.to_bits(), lb.v.y.to_bits());
            assert_eq!(la.v.z.to_bits(), lb.v.z.to_bits());
            assert_eq!(la.rest.to_bits(), lb.rest.to_bits());
        }
        for (ga, gb) in a.d.g.iter().zip(&b.d.g) {
            assert_eq!(ga.x.x.to_bits(), gb.x.x.to_bits());
            assert_eq!(ga.x.y.to_bits(), gb.x.y.to_bits());
            assert_eq!(ga.x.z.to_bits(), gb.x.z.to_bits());
            assert_eq!(ga.life.to_bits(), gb.life.to_bits());
        }
    }

    #[test]
    fn debris_step_bit_exact_vs_b0_and_empty_inputs() {
        // 1. Degenerate empty debris multi-tick
        let mut empty = Snow::new(Detail::FINE);
        empty.reset(-4.0);
        for _ in 0..5 {
            empty.d.step(1.0 / 60.0, &mut empty.f, &empty.w);
        }
        assert!(empty.d.l.is_empty() && empty.d.g.is_empty());

        // 2. Multi-tick bit-exact parity with spheres + breaks + scratch reuse
        let mut s_b0 = make_burst_scene();
        let mut s_sn = make_burst_scene();
        for tick in 0..12 {
            let sph = Sphere {
                c: v3(0.1 * tick as f32, 0.5, 4.0),
                r: 0.35,
                v: v3(0.8, 0.0, 0.2),
            };
            s_b0.d.spheres.push(sph);
            s_sn.d.spheres.push(sph);
            s_b0.d.step_b0(1.0 / 60.0, &mut s_b0.f, &s_b0.w);
            s_sn.d.step(1.0 / 60.0, &mut s_sn.f, &s_sn.w);
        }
        assert_debris_exact(&s_b0, &s_sn);

        // 3. Dense -> empty -> dense scratch reuse must leave zero stale stones/felt/born
        s_b0.d.l.clear();
        s_b0.d.g.clear();
        s_sn.d.l.clear();
        s_sn.d.g.clear();
        s_b0.d.step_b0(1.0 / 60.0, &mut s_b0.f, &s_b0.w);
        s_sn.d.step(1.0 / 60.0, &mut s_sn.f, &s_sn.w);
        assert_debris_exact(&s_b0, &s_sn);
        for k in 0..32 {
            let p = v3(0.05 * k as f32, 0.8, 4.0);
            s_b0.d.lump(p, v3(0.0, -0.5, 0.0), 0.025, 0.02, 0.9, 1.0);
            s_sn.d.lump(p, v3(0.0, -0.5, 0.0), 0.025, 0.02, 0.9, 1.0);
        }
        for _ in 0..4 {
            s_b0.d.step_b0(1.0 / 60.0, &mut s_b0.f, &s_b0.w);
            s_sn.d.step(1.0 / 60.0, &mut s_sn.f, &s_sn.w);
        }
        assert_debris_exact(&s_b0, &s_sn);
    }

    #[test]
    #[ignore]
    fn bench_w12b_debris_race() {
        // Steady-state leaning + crumbs (60 ticks after 20-tick settle)
        let mut s_b0 = make_steady_scene();
        let mut s_sn = make_steady_scene();
        for _ in 0..20 {
            s_b0.d.step_b0(1.0 / 60.0, &mut s_b0.f, &s_b0.w);
            s_sn.d.step(1.0 / 60.0, &mut s_sn.f, &s_sn.w);
        }
        assert_debris_exact(&s_b0, &s_sn);
        let t0 = Instant::now();
        for _ in 0..60 {
            s_b0.d.step_b0(black_box(1.0 / 60.0), &mut s_b0.f, &s_b0.w);
        }
        let us_steady_b0 = t0.elapsed().as_secs_f64() * 1e6 / 60.0;
        let t0 = Instant::now();
        for _ in 0..60 {
            s_sn.d.step(black_box(1.0 / 60.0), &mut s_sn.f, &s_sn.w);
        }
        let us_steady_sn = t0.elapsed().as_secs_f64() * 1e6 / 60.0;
        assert_debris_exact(&s_b0, &s_sn);

        // Heavy burst scene (30 ticks after 5-tick warmup)
        let mut b_b0 = make_burst_scene();
        let mut b_sn = make_burst_scene();
        for _ in 0..5 {
            b_b0.d.step_b0(1.0 / 60.0, &mut b_b0.f, &b_b0.w);
            b_sn.d.step(1.0 / 60.0, &mut b_sn.f, &b_sn.w);
        }
        let t0 = Instant::now();
        for _ in 0..30 {
            b_b0.d.step_b0(black_box(1.0 / 60.0), &mut b_b0.f, &b_b0.w);
        }
        let us_burst_b0 = t0.elapsed().as_secs_f64() * 1e6 / 30.0;
        let t0 = Instant::now();
        for _ in 0..30 {
            b_sn.d.step(black_box(1.0 / 60.0), &mut b_sn.f, &b_sn.w);
        }
        let us_burst_sn = t0.elapsed().as_secs_f64() * 1e6 / 30.0;
        assert_debris_exact(&b_b0, &b_sn);

        println!(
            "[RACE Debris::step] steady(2400 lumps): B0={us_steady_b0:.2} us -> SN2={us_steady_sn:.2} us ({:.2}x) | burst(9000 lumps): B0={us_burst_b0:.2} us -> SN2={us_burst_sn:.2} us ({:.2}x)",
            us_steady_b0 / us_steady_sn,
            us_burst_b0 / us_burst_sn
        );
    }
}

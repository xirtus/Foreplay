//! Loose sand: rigid clods that split again on impact, grains, water drops and spray.
use crate::field::*;
use crate::util::*;
use crate::volume::Walls;
use foreplay_lattice::pile::{Habit, Pile, Plane, Stone};
use foreplay_lattice::shatter::Stuff;

pub const MAXL: usize = 2600;
pub const MAXG: usize = 22000;
pub const SHAPES: usize = 10;

#[derive(Debug, Clone, Copy)]
pub struct Lump {
    pub x: V3,
    pub v: V3,
    pub q: Q,
    pub w: V3,
    pub r: f32,
    pub kg: f32,
    pub shape: u8,
    pub tone: f32,
    pub s: f32, // saturation: sets strength and colour
    pub rest: f32,
    pub age: f32,
    pub plate: f32,
    /// its own number for as long as it exists
    pub id: u32,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Sand,
    Drop,
    Spray,
}
#[derive(Debug, Clone, Copy)]
pub struct Grain {
    pub x: V3,
    pub v: V3,
    pub r: f32,
    pub kg: f32,
    pub s: f32,
    pub life: f32,
    pub life0: f32,
    pub kind: Kind,
    /// its own number for as long as it exists, for the picture
    pub seed: u32,
}
#[derive(Debug, Clone, Copy, Default)]
pub struct Sphere {
    pub c: V3,
    pub r: f32,
    pub v: V3,
}
#[derive(Debug)]
pub struct Debris {
    pub l: Vec<Lump>,
    pub g: Vec<Grain>,
    pub rng: Rng,
    pub wind: V3,
    pub time: f32,
    pub spheres: Vec<Sphere>,
    pub out_l: Vec<Vec<f32>>,
    pub out_g: Vec<f32>,
    pub out_w: Vec<f32>,
    pub out_m: Vec<f32>,
    pub breaks: u32,
    seeds: u32,
    ids: u32,
    /// breaks as the browser version does, by numbers of its own
    pub as_in_browser: bool,
    /// what the clods remember of leaning on each other
    pile: Pile,
    /// (x, z, strength) where something fell into water
    pub plops: Vec<(f32, f32, f32)>,
}
impl Default for Debris {
    fn default() -> Self {
        Self::new()
    }
}

/// The blow in m/s that a clod bears. Big clods carry more flaws, so they go first.
fn bears(s: f32, r: f32) -> f32 {
    (0.7 + 2.6 * cohesion(s)) * (0.04 / r.max(0.004)).dpowf(0.40)
}
/// A clod that broke: place, speed, kg, size, saturation, and the way out of what it hit.
type Broken = (V3, V3, f32, f32, f32, V3);

impl Debris {
    pub fn new() -> Debris {
        Debris {
            l: Vec::with_capacity(MAXL),
            g: Vec::with_capacity(MAXG),
            rng: Rng(0x9e3779b9),
            wind: v3(0.5, 0.0, 0.2),
            time: 0.0,
            spheres: vec![],
            out_l: (0..SHAPES).map(|_| Vec::new()).collect(),
            out_g: vec![],
            out_w: vec![],
            out_m: vec![],
            breaks: 0,
            seeds: 0,
            ids: 0,
            as_in_browser: false,
            // set by the slope of a heap of such clods, about 30 degrees (`pile::tests::slopes`)
            pile: Pile::new(Habit {
                grip: 0.7,
                roll: 0.6,
                ..Habit::default()
            }),
            plops: vec![],
        }
    }
    pub fn mass(&self) -> f32 {
        self.l.iter().map(|l| l.kg).sum::<f32>() + self.g.iter().map(|g| g.kg).sum::<f32>()
    }
    pub fn lump(&mut self, x: V3, v: V3, r: f32, kg: f32, s: f32, plate: f32) -> bool {
        if self.l.len() >= MAXL {
            return false;
        }
        let rg = &mut self.rng;
        let q = if plate < 0.8 {
            qnorm([rg.s() * 0.3, rg.s(), rg.s() * 0.3, 1.0])
        } else {
            qnorm([rg.s(), rg.s(), rg.s(), rg.s()])
        };
        let sp = v.len() * 1.2 + 0.6;
        let w = rg.dir() * (sp * rg.f() * (0.10 / (r + 0.03)).min(4.0));
        // the first four are soft dollops, for sand that runs
        let soft = if self.as_in_browser { 0.7 } else { 0.95 };
        let shape = if s > soft {
            rg.u() % 4
        } else if self.as_in_browser {
            rg.u() % SHAPES as u32
        } else {
            4 + rg.u() % (SHAPES as u32 - 4) // broken faces
        } as u8;
        let tone = rg.f();
        self.ids = self.ids.wrapping_add(1);
        self.l.push(Lump {
            id: self.ids,
            x,
            v,
            q,
            w,
            r,
            kg,
            shape,
            tone,
            s,
            rest: 0.0,
            age: 0.0,
            plate,
        });
        true
    }
    #[allow(clippy::too_many_arguments)]
    pub fn grain(&mut self, x: V3, v: V3, r: f32, kg: f32, s: f32, life: f32, kind: Kind) -> bool {
        if self.g.len() >= MAXG {
            return false;
        }
        self.seeds = self.seeds.wrapping_add(1);
        self.g.push(Grain {
            seed: self.seeds,
            x,
            v,
            r,
            kg,
            s,
            life,
            life0: life,
            kind,
        });
        true
    }
    /// A piece of flowing sand that carries on as a loose grain, and looks the same as before.
    pub fn carry_on(&mut self, p: &crate::mpm::Particle, r: f32) -> bool {
        let ok = self.grain(p.x, p.v, r, p.kg, p.m.s, 6.0, Kind::Sand);
        if let (true, Some(g)) = (ok, self.g.last_mut()) {
            g.seed = crate::mpm::seed(p);
        }
        ok
    }
    /// Shatter `kg` of sand at x. Damp sand gives clods with a power-law size spread, dry sand
    /// only grains, soaked sand heavy dollops. Mass that found no slot is returned.
    #[allow(clippy::too_many_arguments)]
    pub fn burst(&mut self, x: V3, v: V3, kg: f32, r: f32, spread: f32, s: f32, n: V3) -> f32 {
        let q = clamp(cohesion(s), 0.0, 1.2) / 1.2;
        let rho = 1650.0;
        let mut left = kg;
        let lumps = kg * lerp(0.0, 0.80, q.sqrt()).max(if s > 0.95 { 0.5 } else { 0.0 });
        let mut used = 0.0;
        let rmax = (lumps / rho * 0.2387).dcbrt() * lerp(0.35, 0.72, q);
        if !self.as_in_browser {
            let whole = (kg / rho * 0.2387).dcbrt();
            let hard = (v.len() + spread) / bears(s, whole);
            // slurry has no strength, and falls in a few heavy dollops
            let stuff = if s > 0.95 {
                Stuff::sand(1.2)
            } else {
                Stuff::sand(cohesion(s))
            };
            let least = 4.18879 * 0.004f32.powi(3) * rho / kg.max(1e-9);
            let mut rng = Rng(self.rng.u() | 1);
            let mut pieces = 0;
            stuff.shatter(hard, least, &mut rng, |g, share| {
                pieces += 1;
                let rr = whole * share.dcbrt();
                let d = g.dir();
                let d = if d.dot(n) < 0.0 {
                    d - n * (d.dot(n) * 1.7)
                } else {
                    d
                };
                // small pieces fly fastest
                let sp = spread * (0.25 + 0.9 * g.f()) * (0.03 / (rr + 0.012)).min(1.5).sqrt();
                let p = x + d * ((r - rr).max(0.0) * g.f().sqrt());
                let vel = v * (0.75 + 0.35 * g.f()) + d * sp;
                let ok = pieces <= 160 && self.lump(p, vel, rr, share * kg, s, 1.0);
                used += if ok { share * kg } else { 0.0 };
                ok
            });
        }
        for _ in 0..if self.as_in_browser { 120 } else { 0 } {
            if used >= lumps || rmax < 0.004 {
                break;
            }
            let u = self.rng.f();
            let (a, b) = (0.004f32.min(rmax * 0.9).dpowf(-1.35), rmax.dpowf(-1.35));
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
            let vel = v * (0.75 + 0.35 * self.rng.f()) + d * sp;
            if !self.lump(p, vel, rr, m, s, 1.0) {
                break;
            }
            used += m;
        }
        left -= used;
        let ng =
            ((left / kg.max(1e-6)) * lerp(620.0, 220.0, q) * (kg / 1.2).clamp(0.10, 2.2)) as i32;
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
                let rr = 0.0009 + 0.0030 * self.rng.f() * self.rng.f();
                let vel = v * (0.6 + 0.4 * self.rng.f()) + d * sp;
                if self.grain(p, vel, rr, m, s, 6.0, Kind::Sand) {
                    ok += 1;
                }
            }
            left -= m * ok as f32;
        }
        left.max(0.0)
    }
    /// Thrown water: drops with a little spray around them. No sand.
    #[allow(clippy::too_many_arguments)]
    pub fn splash(&mut self, x: V3, v: V3, r: f32, spread: f32, drops: u32, spray: u32) {
        for _ in 0..drops {
            let mut d = self.rng.dir();
            d.y = d.y.abs();
            let f = self.rng.f();
            let p = x + d * (r * self.rng.f());
            let vel = v * (0.5 + 0.7 * self.rng.f()) + d * (spread * (0.3 + f));
            let rr = 0.0014 + 0.0040 * self.rng.f() * self.rng.f();
            self.grain(p, vel, rr, 0.0, 1.0, 3.0, Kind::Drop);
        }
        for _ in 0..spray {
            let mut d = self.rng.dir();
            d.y = d.y.abs() * 0.8;
            let p = x + d * (r * self.rng.f());
            let vel = v * 0.6 + d * (spread * 0.6);
            let (life, rr) = (0.5 + 0.9 * self.rng.f(), r * (0.35 + 0.6 * self.rng.f()));
            self.grain(p, vel, rr, 0.0, 1.0, life, Kind::Spray);
        }
    }
    /// Move the clods. They lean on each other, grip and roll, so a load of them lies in a heap, until
    /// those at the bottom have crumbled into the beach.
    fn lean(
        &mut self,
        dt: f32,
        field: &mut Field,
        world: &Walls,
        spheres: &[Sphere],
        born: &mut Vec<Broken>,
    ) {
        let has = !world.none();
        let crowded = self.l.len() > MAXL * 3 / 4;
        let round = |p: &Lump| p.r * 0.62 * lerp(0.6, 1.0, p.plate);
        let doze = self.pile.habit.doze;
        let mut stones: Vec<Stone> = Vec::with_capacity(self.l.len());
        for p in &mut self.l {
            p.age += dt;
            let wd = field.water_depth(p.x.x, p.x.z);
            let under = wd > 0.004 && p.x.y - p.r * 0.5 < field.surf(p.x.x, p.x.z) + wd;
            if under {
                p.s = (p.s + dt * 0.8).min(1.0); // a clod in water falls apart in a second or so
            }
            for b in spheres {
                if p.rest >= doze && (p.x - b.c).len() < b.r + p.r * 0.7 && b.v.dot(b.v) > 0.05 {
                    p.rest = 0.0;
                    p.v = b.v * 0.9 + (p.x - b.c).norm() * 0.3 + v3(0.0, 0.3, 0.0);
                }
            }
            let rho = p.kg / (4.18879 * p.r * p.r * p.r * p.plate).max(1e-9);
            let k = 0.36 * 1.25 * 0.5 / (rho * p.r).max(0.4) * if under { 60.0 } else { 1.0 };
            stones.push(Stone {
                id: p.id,
                x: p.x,
                v: p.v * (1.0 / (1.0 + k * p.v.len() * dt)),
                w: p.w,
                r: round(p),
                kg: p.kg.max(1e-6),
                still: p.rest,
                stick: cohesion(p.s) * 1000.0,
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
                add(0, land.normal(s.x.x, s.x.z, 0.03), at, V3::default());
            }
            if has {
                let d = world.near(s.x);
                if d < reach {
                    let n = world.near_grad(s.x);
                    add(1, n, s.x - n * d, V3::default());
                }
            }
            for (key, b) in (2..=u8::MAX).zip(spheres) {
                let n = (s.x - b.c).norm();
                add(key, n, b.c + n * b.r, b.v);
            }
        });
        for (p, s) in self.l.iter_mut().zip(&stones) {
            let (was, slept) = (p.x.y, p.rest >= doze && s.still >= doze);
            (p.x, p.v, p.w) = (s.x, s.v, s.w);
            p.rest = if slept { p.rest + dt } else { s.still };
            p.q = qspin(p.q, p.w, dt);
            let top = field.surf(p.x.x, p.x.z);
            let wd = field.water_depth(p.x.x, p.x.z);
            if wd > 0.01 && was > top + wd && p.x.y <= top + wd && p.r > 0.008 {
                self.plops.push((p.x.x, p.x.z, p.v.len() * p.r * 12.0));
            }
        }
        let mut i = 0;
        while i < self.l.len() {
            let (p, hit) = (self.l[i], stones[i].hit);
            let inside = Field::inside(p.x.x, p.x.z);
            let ground = field.surf(p.x.x, p.x.z);
            let low = p.x.y - round(&p) * 1.5 < ground;
            let under = field.water_depth(p.x.x, p.x.z) > 0.004 && low;
            let (hit, n) = (
                hit.len(),
                if hit.len() > 0.0 {
                    hit.norm()
                } else {
                    v3(0.0, 1.0, 0.0)
                },
            );
            if low && hit > 1.4 && p.kg > 0.05 {
                field.apply_contact(&foreplay_ground::GroundContact {
                    flat: 0.0,
                    ..foreplay_ground::GroundContact::paw(
                        [p.x.x, p.x.z],
                        0.0,
                        (p.r * 1.2).max(0.03),
                        0.4 * 80.0,
                    )
                });
            }
            let bears = bears(p.s, p.r);
            let hold = if p.s > 0.90 {
                0.35
            } else if crowded {
                1.0
            } else {
                24.0
            };
            if (hit > bears && p.age > 0.03 && p.r > 0.005) || (under && p.s > 0.995 && p.r > 0.012)
            {
                self.breaks += 1;
                born.push((
                    p.x + n * (round(&p) * 0.3),
                    p.v + n * 0.1,
                    p.kg,
                    p.r,
                    p.s,
                    n,
                ));
            } else if (low && p.rest > hold) || (!inside && p.rest > doze) || p.age > 120.0 {
                let r = p.r * 0.55;
                field.deposit(p.x.x, p.x.z, p.kg, r, r, 0.0, p.s, 0.75, 0.0);
            } else if p.x.y < -30.0 {
                field.lost += p.kg as f64;
            } else {
                i += 1;
                continue;
            }
            self.l.swap_remove(i);
            stones.swap_remove(i);
        }
    }
    pub fn step(&mut self, dt: f32, field: &mut Field, world: &Walls) {
        self.time += dt;
        self.plops.clear();
        let has = !world.none();
        // the browser lets a thrown clod come to rest in thin air once there are drips on the beach
        let old = field.as_in_browser;
        let near = |p: V3| if old { world.sample(p) } else { world.near(p) };
        let away = |p: V3| {
            if old {
                world.grad(p)
            } else {
                world.near_grad(p)
            }
        };
        let mut born: Vec<Broken> = vec![];
        let spheres = std::mem::take(&mut self.spheres);
        let mut i = 0;
        let crowded = self.l.len() > MAXL * 3 / 4;
        if !old {
            self.lean(dt, field, world, &spheres, &mut born);
        }
        while old && i < self.l.len() {
            let mut p = self.l[i];
            p.age += dt;
            let s = field.surf(p.x.x, p.x.z);
            let wd = field.water_depth(p.x.x, p.x.z);
            let under = wd > 0.004 && p.x.y - p.r * 0.5 < s + wd;
            if under {
                p.s = (p.s + dt * 0.8).min(1.0); // a clod in water falls apart in a second or so
            }
            if p.rest > 0.25 {
                p.rest += dt;
                let mut wake = s < p.x.y - p.r * 1.6 - 0.02 && !(has && near(p.x) < p.r * 1.5);
                for b in &spheres {
                    if (p.x - b.c).len() < b.r + p.r * 0.7 && b.v.dot(b.v) > 0.05 {
                        wake = true;
                        p.v = b.v * 0.9 + (p.x - b.c).norm() * 0.3 + v3(0.0, 0.3, 0.0);
                    }
                }
                if wake {
                    p.rest = 0.0;
                    self.l[i] = p;
                    i += 1;
                    continue;
                }
                let hold = if p.s > 0.90 {
                    0.35
                } else if crowded {
                    1.0
                } else {
                    24.0
                };
                if p.rest > hold || !Field::inside(p.x.x, p.x.z) {
                    field.deposit(
                        p.x.x,
                        p.x.z,
                        p.kg,
                        p.r * 0.55,
                        p.r * 0.55,
                        0.0,
                        p.s,
                        0.75,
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
            let rho = p.kg / (4.18879 * p.r * p.r * p.r * p.plate).max(1e-9);
            let k = 0.36 * 1.25 * 0.5 / (rho * p.r).max(0.4) * if under { 60.0 } else { 1.0 };
            let sp = p.v.len();
            p.v = p.v * (1.0 / (1.0 + k * sp * dt));
            let was = p.x.y;
            p.x += p.v * dt;
            if wd > 0.01 && was > s + wd && p.x.y <= s + wd && p.r > 0.008 {
                self.plops.push((p.x.x, p.x.z, sp * p.r * 12.0));
            }
            p.q = qspin(p.q, p.w, dt);
            let mut contact = false;
            let mut hit = 0.0f32;
            let mut hn = v3(0.0, 1.0, 0.0);
            let rr = p.r * 0.62 * lerp(0.6, 1.0, p.plate);
            if p.x.y - rr < s {
                let n = field.normal(p.x.x, p.x.z, 0.03);
                let vn = p.v.dot(n);
                p.x.y = s + rr;
                if vn < 0.0 {
                    hit = -vn;
                    hn = n;
                    let t = p.v - n * vn;
                    let grip = (0.9 * hit + 9.81 * dt * 1.0) / t.len().max(1e-4);
                    p.v = t * (1.0 - grip.min(1.0)) + n * (hit * 0.02);
                    p.w = n.cross(p.v) * (1.0 / p.r.max(0.01)) * 0.7;
                }
                contact = true;
                if hit > 1.4 && p.kg > 0.05 {
                    field.apply_contact(&foreplay_ground::GroundContact {
                        flat: 0.0,
                        ..foreplay_ground::GroundContact::paw(
                            [p.x.x, p.x.z],
                            0.0,
                            (p.r * 1.2).max(0.03),
                            0.4 * 80.0,
                        )
                    });
                }
            }
            if has {
                let d = near(p.x);
                if d < rr {
                    let n = away(p.x);
                    p.x += n * (rr - d);
                    let vn = p.v.dot(n);
                    if vn < 0.0 {
                        hit = hit.max(-vn);
                        hn = n;
                        let t = p.v - n * vn;
                        p.v = t * 0.7 + n * (-vn * 0.04);
                        p.w = n.cross(p.v) * (0.7 / p.r.max(0.01));
                    }
                    contact = true;
                }
            }
            for b in &spheres {
                let d = p.x - b.c;
                let l = d.len();
                if l < b.r + rr {
                    let n = d.norm();
                    p.x = b.c + n * (b.r + rr);
                    let vn = (p.v - b.v).dot(n);
                    if vn < 0.0 {
                        hit = hit.max(-vn * 0.8);
                        hn = n;
                        p.v = p.v - n * (vn * 1.05);
                    }
                }
            }
            // big clods carry more flaws, so they go first
            let c = cohesion(p.s);
            let vcrit = (0.7 + 2.6 * c) * (0.04 / p.r.max(0.004)).dpowf(0.40);
            if (hit > vcrit && p.age > 0.03 && p.r > 0.005) || (under && p.s > 0.995 && p.r > 0.012)
            {
                self.breaks += 1;
                born.push((p.x + hn * rr * 0.3, p.v + hn * 0.1, p.kg, p.r, p.s, hn));
                self.l.swap_remove(i);
                continue;
            }
            let slow = p.v.dot(p.v) < 0.02;
            p.rest = if contact && slow { p.rest + dt } else { 0.0 };
            if contact {
                p.w = p.w * (1.0 - 5.0 * dt).max(0.0);
            }
            if p.x.y < -30.0 || p.age > 60.0 {
                field.lost += p.kg as f64;
                self.l.swap_remove(i);
                continue;
            }
            self.l[i] = p;
            i += 1;
        }
        for (x, v, kg, r, s, n) in born {
            // half of a broken clod stays where it fell
            // Sand full of water does not fly apart: the water has to flow through the pores first, so
            // most of it slumps where it lands and the rest rolls off slowly in clumps.
            let sop = smooth(0.80, 0.93, s);
            let stay = kg * if old { 0.45 } else { 0.65 * sop };
            let calm = if old { 1.0 } else { lerp(1.0, 0.3, sop) };
            field.deposit(x.x, x.z, stay, r * 0.8, r * 0.8, 0.0, s, 0.85, 0.5);
            let spread = (0.22 + 0.25 * v.len()) * calm;
            let left = self.burst(x, v * (0.5 * calm), kg - stay, r * 0.8, spread, s, n);
            if left > 0.0 {
                field.deposit(x.x, x.z, left, r, r, 0.0, s, 1.0, 0.5);
            }
        }
        self.spheres = spheres;
        let t = self.time;
        let wind = self.wind;
        let mut i = 0;
        while i < self.g.len() {
            let mut g = self.g[i];
            g.life -= dt;
            let vt = match g.kind {
                Kind::Sand => 2.2 + 1600.0 * g.r,
                Kind::Drop => 3.0 + 1200.0 * g.r,
                Kind::Spray => 0.7,
            };
            let k = 9.81 / vt;
            let air = if g.kind == Kind::Spray {
                wind + v3(
                    vn3(v3(g.x.y * 1.7, g.x.z * 1.7, t * 0.7)),
                    vn3(v3(g.x.z * 1.7 + 9.0, g.x.x * 1.7, t * 0.7)) * 0.4,
                    vn3(v3(g.x.x * 1.7 + 4.0, g.x.y * 1.7, t * 0.7)),
                )
            } else {
                wind
            };
            let e = 1.0 / (1.0 + k * dt);
            g.v = v3(
                (g.v.x + k * dt * air.x) * e,
                (g.v.y - 9.81 * dt + k * dt * air.y) * e,
                (g.v.z + k * dt * air.z) * e,
            );
            g.x += g.v * dt;
            let s = field.surf(g.x.x, g.x.z);
            let top = s + field.water_depth(g.x.x, g.x.z);
            let mut dead = g.life <= 0.0;
            match g.kind {
                Kind::Spray => {
                    g.r += dt * 0.12;
                    if g.x.y < top + 0.02 {
                        g.x.y = top + 0.02;
                        g.v.y = g.v.y.abs() * 0.2;
                    }
                }
                Kind::Drop => {
                    if g.x.y < top || (has && near(g.x) < 0.0) {
                        dead = true;
                        if top < s + 0.001 && Field::inside(g.x.x, g.x.z) && g.r > 0.0022 {
                            // a dark spot on dry sand
                            let (i, j) = (
                                ((g.x.x + HALF) / CELL) as usize,
                                ((g.x.z + HALF) / CELL) as usize,
                            );
                            let q = j * N + i;
                            field.ds[q] = field.ds[q].max(0.30 * (1.0 - field.sat(q)));
                            let t = (j / TILE) * NT + i / TILE;
                            field.moist[t] = 1;
                            field.dirty[t] = 3;
                        }
                    }
                }
                Kind::Sand => dead |= g.x.y < s || (has && near(g.x) < 0.0),
            }
            if dead {
                if g.kg > 0.0 {
                    field.drop_grain(g.x.x, g.x.z, g.kg, g.s);
                }
                self.g.swap_remove(i);
                continue;
            }
            self.g[i] = g;
            i += 1;
        }
    }
    pub fn export(&mut self) {
        for o in self.out_l.iter_mut() {
            o.clear();
        }
        for p in &self.l {
            // moisture and tone share one channel: whole part tone, fraction moisture
            self.out_l[p.shape as usize].extend_from_slice(&[
                p.x.x,
                p.x.y,
                p.x.z,
                p.r,
                p.q[0],
                p.q[1],
                p.q[2],
                p.q[3],
                1.0,
                p.plate,
                1.0,
                (p.tone * 15.0).floor() + p.s * 0.98,
            ]);
        }
        self.out_g.clear();
        self.out_w.clear();
        self.out_m.clear();
        for g in &self.g {
            match g.kind {
                Kind::Spray => {
                    let a = clamp(g.life / g.life0, 0.0, 1.0);
                    self.out_m.extend_from_slice(&[
                        g.x.x,
                        g.x.y,
                        g.x.z,
                        g.r,
                        g.v.x,
                        g.v.y,
                        g.v.z,
                        a * a * smooth(1.0, 0.9, a),
                    ]);
                }
                Kind::Drop => self
                    .out_w
                    .extend_from_slice(&[g.x.x, g.x.y, g.x.z, g.r, g.v.x, g.v.y, g.v.z, 1.0]),
                Kind::Sand => self
                    .out_g
                    .extend_from_slice(&[g.x.x, g.x.y, g.x.z, g.r, g.v.x, g.v.y, g.v.z, g.s]),
            }
        }
    }
}

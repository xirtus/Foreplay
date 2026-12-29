//! Snowballs in flight and what they do where they land.
use super::arms::Thrown;
use super::env::{Env, Surface};
use super::{Event, c3, g3};
use crate::util::{clamp, lerp};
use crate::{Snow, v3, volume::Mesh};
use bevy_math::{EulerRot, Quat, Vec3};

#[derive(Clone, Debug)]
pub struct Flying {
    pub p: Vec3,
    pub v: Vec3,
    pub q: Quat,
    spin: Vec3,
    pub r: f32,
    pub kg: f32,
    pub pack: f32,
    /// packed so hard in the cold that it hits like ice
    ice: bool,
    age: f32,
    pub mesh: Mesh,
    pub id: u32,
    /// who threw it: 0 the walker, 1 and on the rivals
    pub by: u8,
}
#[derive(Clone, Copy, Debug)]
enum What {
    Ground,
    Built,
    Thing(Surface),
    /// someone, and where on them
    Person(usize, u8),
}
#[derive(Clone, Copy, Debug)]
struct Meet {
    t: f32,
    p: Vec3,
    n: Vec3,
    what: What,
}
/// Speed that lands on `to`: the flatter of the two arcs, or 45 degrees when it is out of reach.
pub fn lob(from: Vec3, to: Vec3, speed: f32) -> Vec3 {
    let d = to - from;
    let (x, g, v2) = (d.x.hypot(d.z).max(1e-3), 9.81 * 1.04, speed * speed);
    let q = v2 * v2 - g * (g * x * x + 2.0 * d.y * v2);
    let t = if q < 0.0 {
        std::f32::consts::FRAC_PI_4
    } else {
        (v2 - q.sqrt()).atan2(g * x)
    };
    Vec3::new(d.x / x * t.cos(), t.sin(), d.z / x * t.cos()) * speed
}

#[derive(Debug, Default)]
pub struct Balls {
    pub list: Vec<Flying>,
    next: u32,
    /// everyone who can be hit, set before each step: head, chest, hips, knees as (centre, radius).
    /// The walker is first.
    pub people: Vec<[(Vec3, f32); 5]>,
}
impl Balls {
    pub fn throw(&mut self, s: &mut Snow, t: Thrown, v: Vec3) {
        let r = &mut s.d.rng;
        let spin = Vec3::new(r.f() * 14.0 - 7.0, r.f() * 6.0 - 3.0, r.f() * 14.0 - 7.0);
        self.next += 1;
        self.list.push(Flying {
            p: t.p,
            v,
            q: t.q,
            spin,
            r: t.r,
            kg: t.kg,
            pack: t.pack,
            ice: t.pack > 0.85 && s.f.temp < -8.0,
            age: 0.0,
            mesh: t.mesh,
            id: self.next,
            by: 0,
        });
    }
    /// A ball thrown by rival `by` (1 and on).
    pub fn throw_by(&mut self, s: &mut Snow, t: Thrown, v: Vec3, by: u8) {
        self.throw(s, t, v);
        if let Some(b) = self.list.last_mut() {
            b.by = by;
        }
    }
    /// The first person the ball meets between `a` and `b`, as (fraction, who, part, point, normal).
    fn person(&self, by: u8, age: f32, a: Vec3, b: Vec3, r: f32) -> Option<Meet> {
        let d = b - a;
        let dd = d.length_squared().max(1e-12);
        let mut best: Option<Meet> = None;
        for (w, ps) in self.people.iter().enumerate() {
            if w == by as usize && age < 0.35 {
                continue;
            }
            for (k, (c, cr)) in ps.iter().enumerate() {
                let rr = cr + r;
                let m = a - *c;
                let bq = m.dot(d);
                let cq = m.length_squared() - rr * rr;
                let disc = bq * bq - dd * cq;
                if disc < 0.0 {
                    continue;
                }
                let t = if cq < 0.0 {
                    0.0
                } else {
                    (-bq - disc.sqrt()) / dd
                };
                if !(0.0..=1.0).contains(&t) || best.is_some_and(|x| x.t <= t) {
                    continue;
                }
                let p = a + d * t;
                best = Some(Meet {
                    t,
                    p,
                    n: (p - *c).normalize_or(-d.normalize_or(Vec3::Y)),
                    what: What::Person(w, k as u8),
                });
            }
        }
        best
    }
    pub fn step(&mut self, s: &mut Snow, env: &mut Env, eye: Vec3, dt: f32, out: &mut Vec<Event>) {
        let mut i = 0;
        while i < self.list.len() {
            let b = &mut self.list[i];
            b.age += dt;
            let a = b.p;
            let sp = b.v.length();
            b.v.y -= 9.81 * dt;
            b.v /= 1.0 + 0.5 * 1.25 * 0.47 * std::f32::consts::PI * b.r * b.r / b.kg * sp * dt;
            let n = b.p + b.v * dt;
            // loosely packed balls leave a trail
            if s.d.rng.f() < dt * 60.0 * (1.1 - b.pack) * clamp(sp / 14.0, 0.0, 1.0) {
                let kg = (b.kg * 0.004).min(0.001);
                b.kg -= kg;
                let r = &mut s.d.rng;
                let v = b.v * 0.7 + Vec3::new(r.f() - 0.5, r.f() - 0.5, r.f() - 0.5);
                let size = 0.002 + r.f() * 0.003;
                s.grain(c3(b.p), c3(v), size, kg, 5.0, false);
            }
            let (by, age, r) = (b.by, b.age, b.r);
            let hit = Self::trace(s, env, a, n, r);
            let who = self.person(by, age, a, n, r);
            let m = match (hit, who) {
                (Some(h), Some(w)) => Some(if w.t < h.t { w } else { h }),
                (h, w) => h.or(w),
            };
            let b = &mut self.list[i];
            if let Some(m) = m {
                let b = self.list.remove(i);
                Self::land(s, env, &b, m, eye, out);
                continue;
            }
            b.p = n;
            b.q = (b.q
                * Quat::from_euler(EulerRot::XYZ, b.spin.x * dt, b.spin.y * dt, b.spin.z * dt))
            .normalize();
            if b.p.y < -40.0 || b.age > 12.0 {
                let b = self.list.remove(i);
                s.f.deposit(
                    clamp(b.p.x, -20.0, 20.0),
                    clamp(b.p.z, -20.0, 20.0),
                    b.kg,
                    0.1,
                    0.1,
                    0.0,
                    250.0,
                    1.0,
                    0.5,
                );
                continue;
            }
            i += 1;
        }
    }
    fn trace(s: &mut Snow, env: &Env, a: Vec3, b: Vec3, r: f32) -> Option<Meet> {
        let mut best = env.hit(&mut s.d.rng, a, b, r).map(|e| Meet {
            t: e.t,
            p: e.p,
            n: e.n,
            what: What::Thing(e.what),
        });
        let d = b - a;
        let l = d.length().max(1e-6);
        if let Some(h) = s.raycast(c3(a), c3(d), l + r * 0.6) {
            let t = (h.t / l).min(1.0);
            if best.is_none_or(|b| t < b.t) {
                best = Some(Meet {
                    t,
                    p: a + d * t,
                    n: g3(h.n),
                    what: if h.built { What::Built } else { What::Ground },
                });
            }
        }
        best
    }
    fn land(s: &mut Snow, env: &mut Env, b: &Flying, h: Meet, eye: Vec3, out: &mut Vec<Event>) {
        let (v, sp, p, n) = (b.v, b.v.length(), h.p, h.n);
        let energy = 0.5 * b.kg * sp * sp;
        // near the eye the ball breaks as flowing snow, further away as lumps
        let shatter = |s: &mut Snow, keep: f32| {
            let kg = b.kg * (1.0 - keep);
            let o = c3(p + n * (b.r * 0.8));
            let off = (v - n * (v.dot(n) * 1.25)) * 0.42;
            let soft = matches!(h.what, What::Ground | What::Built);
            if soft && eye.distance(p) < 9.0 && s.flowing() < (s.detail.particles * 2) * 13 / 36 {
                let i = s.mpm_wake(c3(p), 0.034);
                s.mpm_ball(i, o, b.r, kg * 0.55, c3(v * 0.8), b.pack);
                s.burst(
                    o,
                    c3(off + Vec3::Y * 0.5),
                    kg * 0.45,
                    b.r,
                    1.0 + sp * 0.16,
                    330.0,
                    c3(n),
                );
            } else {
                s.burst(o, c3(off), kg, b.r, 1.1 + sp * 0.17, 330.0, c3(n));
            }
        };
        match h.what {
            What::Ground => {
                let r = b.r * (1.3 + sp * 0.05);
                let kg =
                    s.f.carve(p.x, p.y + b.r * 0.3, p.z, r, r * 0.9, r, 0.0, 0.8);
                s.f.apply_contact(&foreplay_ground::GroundContact {
                    flat: 0.6,
                    ..foreplay_ground::GroundContact::paw(
                        [p.x, p.z],
                        0.0,
                        r * 1.1,
                        30.0 + energy * 2.0,
                    )
                });
                s.burst(
                    v3(p.x, p.y + 0.03, p.z),
                    v3(v.x * 0.15, 1.1 + sp * 0.05, v.z * 0.15),
                    kg,
                    r,
                    0.7 + sp * 0.07,
                    190.0,
                    c3(Vec3::Y),
                );
                shatter(s, 0.0);
            }
            What::Person(who, part) => {
                shatter(s, 0.0);
                out.push(Event::Struck {
                    who,
                    by: b.by,
                    part,
                    v,
                    r: b.r,
                    pack: b.pack,
                });
            }
            What::Built => {
                let r = clamp(
                    0.075 + 0.014 * energy.sqrt() + if b.ice { 0.05 } else { 0.0 },
                    0.06,
                    0.36,
                );
                s.world_blast(c3(p - n * (r * 0.25)), r, c3(v), c3(n));
                shatter(s, 0.0);
            }
            What::Thing(Surface::Bough(t)) => {
                env.shake(s, t, p, 0.9, 1.4);
                shatter(s, 0.0);
            }
            What::Thing(k) => {
                let keep = 0.32;
                for _ in 0..7 {
                    let r = &mut s.d.rng;
                    let f = v3(
                        n.x * (1.0 + r.f()) + r.f() * 1.6 - 0.8,
                        r.f() * 1.2 - 0.2,
                        n.z * (1.0 + r.f()) + r.f() * 1.6 - 0.8,
                    );
                    let size = 0.05 + 0.06 * r.f();
                    s.grain(
                        v3(p.x + n.x * 0.06, p.y, p.z + n.z * 0.06),
                        f,
                        size,
                        0.0,
                        1.4,
                        true,
                    );
                }
                let on = p - n * (b.r * 0.96);
                let mut rng = crate::util::Rng(s.d.rng.u() | 1);
                env.splat(
                    s,
                    &mut rng,
                    on,
                    n,
                    b.r * lerp(2.6, 4.2, clamp(sp / 24.0, 0.0, 1.0)),
                    b.kg * keep,
                );
                if !matches!(k, Surface::Trunk(_)) {
                    // flecks thrown outwards that stick around the main splat
                    let t = Vec3::Y.cross(n).normalize_or(Vec3::X);
                    let u = n.cross(t);
                    for _ in 0..5 + (sp / 4.0) as i32 {
                        let (a, d) = (rng.f() * 6.283, 2.0 + 3.4 * rng.f().powf(1.6));
                        let q = on + (t * a.cos() + u * a.sin()) * (b.r * d);
                        let on_board = k != Surface::Board || env.solids.iter().any(|s| matches!(s, super::env::Solid::Board { c, r, .. } if q.distance(*c) < r - 0.03));
                        if on_board {
                            let size = b.r * (0.22 + 0.5 * rng.f() * (1.0 - (d - 2.0) / 5.0));
                            env.splat(s, &mut rng, q, n, size, 0.0);
                        }
                    }
                }
                shatter(s, keep);
                if let Surface::Trunk(Some(t)) = k {
                    env.shake(s, t, Vec3::new(p.x, p.y + 1.6, p.z), 1.1 + sp * 0.06, 1.0);
                }
            }
        }
        out.push(Event::Hit {
            p,
            speed: sp,
            board: matches!(h.what, What::Thing(Surface::Board)),
            wood: matches!(
                h.what,
                What::Thing(Surface::Wood | Surface::Trunk(_) | Surface::Board)
            ),
        });
    }
}

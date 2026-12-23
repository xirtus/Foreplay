// SPDX-License-Identifier: MPL-2.0
//! One explosion, set by how big its fireball should get. It feeds the gas (a burst of fuel in
//! uneven lobes, a skirt of dust along the ground, burning pieces that trail smoke) and says when
//! and how hard its pressure wave reaches a place. The wave is shaped for games, from the general
//! law that it falls with the cube of the distance close by and evenly far away; it is not a
//! table of any real explosive.

use bevy_math::Vec3;

/// Outside air pressure, Pa.
pub const AIR_PRESSURE: f32 = 101_325.0;
const SOUND: f32 = 340.0;
/// How much weaker the wave pulls back than it pushed.
const SUCKS: f32 = 0.35;

/// What to put into the gas during one step, without needing a graphics card to make it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Burst {
    pub from: Vec3,
    pub radius: f32,
    pub velocity: Vec3,
    pub outward: f32,
    /// See `gas::Source`.
    pub heat: f32,
    pub fuel: f32,
    pub soot: f32,
    pub swell: f32,
}

/// Dust or smoke left by something small.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trail {
    pub at: Vec3,
    pub radius: f32,
    pub velocity: Vec3,
    /// kg
    pub dust: f32,
    /// K times kg of air
    pub heat: f32,
    /// g
    pub soot: f32,
}

/// A piece thrown out burning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brand {
    pub at: Vec3,
    pub velocity: Vec3,
    /// 1 when it leaves, 0 when it has gone out.
    pub glow: f32,
    pub landed: bool,
}

/// How a pressure wave hits a place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hit {
    /// Seconds after the explosion.
    pub arrival: f32,
    /// Pa above the air's own pressure.
    pub peak: f32,
    /// How long it pushes, seconds; after that it sucks a little.
    pub lasts: f32,
}

impl Hit {
    /// Pressure at `t` seconds after the explosion, Pa.
    #[must_use]
    pub fn at(&self, t: f32) -> f32 {
        let s = (t - self.arrival) / self.lasts.max(1e-6);
        if s < 0.0 { 0.0 } else { self.peak * (1.0 - s) * (-s).exp() * if s > 1.0 { SUCKS } else { 1.0 } }
    }

    /// Push on a square metre during the pressing part, Pa s.
    #[must_use]
    pub fn impulse(&self) -> f32 {
        self.peak * self.lasts * (-1.0f32).exp()
    }
}

/// What a wall or a piece takes from the wave during one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Push {
    /// N s, for the middle of the piece.
    pub impulse: Vec3,
    /// Highest pressure on it so far in this step, Pa: enough of it breaks glass (about 5,000) or
    /// a brick wall (about 50,000).
    pub peak: f32,
}

#[derive(Clone, Debug)]
pub struct Blast {
    pub at: Vec3,
    /// How big the fireball gets, metres.
    pub radius: f32,
    /// Height of the ground, if there is any near.
    pub ground: Option<f32>,
    /// Fuel, 0 for a dusty charge without flames, 1 for petrol.
    pub fuel: f32,
    /// Dust thrown up, kg; [`Blast::new`] guesses it from the size.
    pub dust: f32,
    /// Pressure at the rim of the fireball, times that of the air.
    pub force: f32,
    lobes: Vec<(Vec3, f32, f32)>,
    brands: Vec<Brand>,
    age: f32,
}

fn next(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_add(0x9e37_79b9);
    let mut h = *seed;
    h = (h ^ (h >> 16)).wrapping_mul(0x85eb_ca6b);
    h = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    (h >> 8) as f32 / 16_777_216.0
}

fn way(seed: &mut u32) -> Vec3 {
    let (z, a) = (next(seed) * 2.0 - 1.0, next(seed) * std::f32::consts::TAU);
    let r = (1.0 - z * z).sqrt();
    Vec3::new(r * a.cos(), z, r * a.sin())
}

impl Blast {
    /// An explosion at `at`; the same `seed` gives the same one.
    #[must_use]
    pub fn new(at: Vec3, radius: f32, ground: Option<f32>, seed: u32) -> Self {
        let mut s = seed.wrapping_mul(7919).wrapping_add(17);
        let low = ground.is_some_and(|g| at.y - g < radius * 0.6);
        let up = |mut d: Vec3| {
            if low {
                d.y = d.y.abs() * 0.9 + 0.08;
            }
            d.normalize()
        };
        // a few far, fast fingers and many small, slow ones: never a ball
        let lobes = (0..30).map(|_| (up(way(&mut s)), 0.35 + 0.95 * next(&mut s).powi(2), 0.35 + 0.95 * next(&mut s).powi(2))).collect();
        let speed = 14.0 * (radius / 3.0).sqrt();
        let brands = (0..12)
            .map(|_| {
                let mut d = up(way(&mut s));
                d.y += 0.35;
                Brand { at: at + d * radius * 0.2, velocity: d.normalize() * speed * (0.7 + 1.5 * next(&mut s)), glow: 1.0, landed: false }
            })
            .collect();
        Self { at, radius, ground, fuel: 1.0, dust: if low { 0.015 * radius.powi(3) } else { 0.0 }, force: 3.0, lobes, brands, age: 0.0 }
    }

    /// Seconds since it went off.
    #[must_use]
    pub fn age(&self) -> f32 {
        self.age
    }

    /// Everything in it happens this much slower than in one of 3 m.
    #[must_use]
    pub fn pace(&self) -> f32 {
        (self.radius / 3.0).sqrt()
    }

    #[must_use]
    pub fn brands(&self) -> &[Brand] {
        &self.brands
    }

    /// Pressure where the front passes at `r` metres, times that of the air.
    fn front(&self, r: f32) -> f32 {
        let k = self.radius / r.max(self.radius * 0.1);
        self.force * (0.75 * k * k * k + 0.25 * k)
    }

    /// The wave at `place`. A wall that faces it feels about twice the pressure.
    #[must_use]
    pub fn hit(&self, place: Vec3) -> Hit {
        let r = place.distance(self.at).max(self.radius * 0.05);
        let mut t = 0.0;
        self.travel(|_, now, to| {
            if to >= r {
                t = now;
            }
            to < r
        });
        Hit { arrival: t, peak: self.front(r) * AIR_PRESSURE, lasts: self.radius / SOUND * 0.9 * (r / self.radius).max(0.3).powf(0.4) }
    }

    /// The push on a flat piece at `middle`, `area` square metres big, that faces `normal` (either
    /// side will do), between two times in seconds after the explosion. It keeps nothing, so ask
    /// from any thread and for steps of any length: no wave gets lost between two of them.
    #[must_use]
    pub fn push(&self, middle: Vec3, normal: Vec3, area: f32, from: f32, to: f32) -> Push {
        let hit = self.hit(middle);
        let part = |t: f32| ((t - hit.arrival) / hit.lasts.max(1e-6)).max(0.0);
        let (a, b) = (part(from), part(to));
        if b <= a {
            return Push::default();
        }
        let n = normal.normalize_or_zero();
        let c = (middle - self.at).normalize_or_zero().dot(n);
        // a wall that faces the blast throws the wave back and feels it twice
        let felt = c.abs() * (1.0 + c.abs());
        let whole = |s: f32| {
            let all = s * (-s).exp();
            let top = (-1.0f32).exp();
            if s > 1.0 { top + (all - top) * SUCKS } else { all }
        };
        let sum = whole(b) - whole(a);
        Push { impulse: n * c.signum() * (hit.peak * hit.lasts * sum * felt * area), peak: hit.at(hit.arrival + a * hit.lasts).max(0.0) * felt }
    }

    /// Radius of the wave at `t` seconds.
    #[must_use]
    pub fn front_at(&self, t: f32) -> f32 {
        let mut r = 0.0;
        self.travel(|from, now, to| {
            if now < t {
                r = from;
            }
            now < t && to.is_finite()
        });
        r
    }

    /// Follows the front outwards in small bits: radius it leaves, time it arrives at the next one,
    /// that radius. A strong front outruns sound.
    fn travel(&self, mut go_on: impl FnMut(f32, f32, f32) -> bool) {
        let (mut r, mut t) = (0.0f32, 0.0);
        loop {
            let step = (r * 0.02).max(self.radius * 0.01);
            t += step / (SOUND * (1.0 + 0.857 * self.front(r + step * 0.5)).sqrt());
            if !go_on(r, t, r + step) {
                return;
            }
            r += step;
        }
    }

    /// Moves on by `dt` and adds what goes into the gas meanwhile.
    pub fn feed(&mut self, dt: f32, bursts: &mut Vec<Burst>, trails: &mut Vec<Trail>) {
        let (r, pace) = (self.radius, self.pace());
        let t = self.age / pace;
        let speed = r / (0.22 * pace);
        if t < 0.10 {
            let grow = (t / 0.10).sqrt();
            // each lobe is a gulp of vapour shot outwards; it burns where it meets the air
            for (i, (d, far, big)) in self.lobes.iter().enumerate() {
                let from = self.at + *d * r * (0.06 + 0.40 * far * grow);
                // some gulps are too rich to burn at once: they are the dark folds between the bright ones
                let (heat, soot) = if i % 2 == 0 { (600.0, 6.0) } else { (1050.0, 1.6) };
                bursts.push(Burst { from, radius: r * 0.21 * big * (0.5 + 0.7 * grow), velocity: *d * speed * far * (1.0 - 0.5 * grow), outward: speed * 0.3, heat, fuel: 6.0 * self.fuel, soot, swell: 7.0 / pace });
            }
            bursts.push(Burst { from: self.at, radius: r * 0.16, velocity: Vec3::ZERO, outward: speed * 0.5, heat: 1300.0, fuel: 3.0 * self.fuel, soot: 0.6, swell: 12.0 / pace });
        }
        if let Some(g) = self.ground.filter(|_| self.dust > 0.0 && t < 0.45) {
            // the wave lifts dust off the ground in a ring that runs out and slows
            let k = t / 0.45;
            let ring = r * (0.35 + 1.05 * k.powf(0.6));
            let mut s = (self.age * 977.0) as u32;
            const ROUND: u32 = 72;
            for i in 0..ROUND {
                let a = (i as f32 + next(&mut s)) / ROUND as f32 * std::f32::consts::TAU;
                // rays of more and less dust
                let ray = 0.15 + 1.9 * next(&mut (i * 31 + 5)).powi(3);
                let d = Vec3::new(a.cos(), 0.0, a.sin());
                let at = Vec3::new(self.at.x, g, self.at.z) + d * ring * (0.85 + 0.25 * ray) + Vec3::Y * r * (0.01 + 0.12 * next(&mut s) * ray * k);
                trails.push(Trail { at, radius: r * 0.09, velocity: (d + Vec3::Y * (0.25 + 0.5 * next(&mut s))) * speed * 0.55 * (1.0 - k) * ray, dust: self.dust * dt / (0.45 * pace) / ROUND as f32 * ray, heat: 0.0, soot: 0.0 });
            }
        }
        for b in &mut self.brands {
            if b.glow <= 0.0 {
                continue;
            }
            if !b.landed {
                b.velocity += (Vec3::NEG_Y * 9.81 - b.velocity * b.velocity.length() * 0.012) * dt;
                b.at += b.velocity * dt;
                if self.ground.is_some_and(|g| b.at.y <= g) {
                    b.landed = true;
                    b.at.y = self.ground.unwrap_or(0.0);
                    b.velocity = Vec3::ZERO;
                }
            }
            b.glow -= dt / (0.9 * pace);
            let much = 0.2 * r.powi(2) * dt * b.glow.max(0.0).powi(2);
            trails.push(Trail { at: b.at, radius: r * 0.035, velocity: b.velocity * 0.3, dust: 0.0, heat: 900.0 * much * 0.1, soot: 0.5 * much });
        }
        self.age += dt;
    }

    /// True when nothing more comes out of it. The gas goes on by itself.
    #[must_use]
    pub fn spent(&self) -> bool {
        self.age > self.pace() * 0.5 && self.brands.iter().all(|b| b.glow <= 0.0)
    }
}

#[cfg(feature = "gas")]
impl From<Burst> for crate::gas::Source {
    fn from(b: Burst) -> Self {
        Self { velocity: b.velocity, outward: b.outward, grip: 40.0, heat: b.heat, fuel: b.fuel, soot: b.soot, swell: b.swell, rate: 60.0, ragged: 1.3, rag_size: b.radius * 0.45, soft: 0.5, ..Self::ball(b.from, b.radius) }
    }
}

#[cfg(feature = "gas")]
impl From<Trail> for crate::gas::Puff {
    fn from(t: Trail) -> Self {
        Self { at: t.at, radius: t.radius, velocity: t.velocity, drags: 40.0 * t.dust + 0.0008 * t.heat + 0.8 * t.soot, dust: t.dust, heat: t.heat, soot: t.soot, fuel: 0.0 }
    }
}

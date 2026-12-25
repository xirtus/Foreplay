// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A skier with a body: what the snow does to [`Skier`] is what [`Downhill`] shows.

use crate::ski::{Skier, Skis, Wish};
use foreplay_motion::duo::Build;
use bevy_math::Vec3;
use foreplay_motion::ski::{Downhill, Ride, Skiing};
use foreplay_motion::skeleton::Globals;
use foreplay_motion::tumble::{Soft, Tumble};
use foreplay_snow::cover::{Cover, Land, Plank, strength};

pub struct Rider {
    pub skier: Skier,
    pub body: Downhill,
    pub now: Skiing,
    /// While they have lost it.
    pub tumble: Option<Tumble>,
    was: Globals,
}

/// What a part of a body meets at a place.
fn soft(land: &impl Land, cover: &Cover, p: Vec3) -> Soft {
    const E: f32 = 0.20;
    let c = cover.column(land, p.x, p.z);
    let top = |x: f32, z: f32| cover.top(land, x, z);
    let out = Vec3::new(top(p.x - E, p.z) - top(p.x + E, p.z), 2.0 * E, top(p.x, p.z - E) - top(p.x, p.z + E)).normalize();
    Soft { top: c.top(), out, rho: c.rho, bears: c.push(p.y.min(c.top() - 0.01)), yields: 0.5 * strength(c.rho) }
}

impl Rider {
    /// Standing on the snow at a place, facing `yaw`, on these skis.
    pub fn new(build: Build, skis: Skis, land: &impl Land, cover: &Cover, (x, z): (f32, f32), yaw: f32) -> Self {
        let own = crate::ski::Build { size: build.size, ..Default::default() };
        let mut skier = Skier::new(land, cover, x, z, yaw).with(own, skis);
        skier.legs = 0.94 * own.size;
        skier.at.y = cover.top(land, x, z) + skier.legs;
        let mut rider = Self { skier, body: Downhill::new(build, yaw), now: Skiing::default(), tumble: None, was: Globals::default() };
        rider.show(1.0 / 60.0, &Wish::default(), land, cover);
        rider
    }

    pub fn step(&mut self, dt: f32, wish: &Wish, land: &impl Land, cover: &mut Cover) {
        if let Some(t) = &mut self.tumble {
            t.step(dt, &|p| soft(land, cover, p));
            for h in &t.hits {
                let way = h.velocity.with_y(0.0).normalize_or(Vec3::Z);
                let half = h.wide + 0.5 * dt * h.velocity.with_y(0.0).length();
                cover.press(land, &Plank { x: h.at.x, z: h.at.z, along: (way.x, way.z), half, wide: h.wide }, h.kpa);
            }
            let s = &mut self.skier;
            (s.at, s.velocity) = (t.at(), t.moves());
            (s.spray.0, s.burst.0, s.load, s.buried) = (0.0, 0.0, 0.0, cover.top(land, s.at.x, s.at.z) - s.at.y);
            t.show(&mut self.now);
            return;
        }
        self.was.clone_from(&self.now.body);
        self.skier.step(dt, wish, land, cover);
        self.show(dt, wish, land, cover);
    }

    /// They lose it: their skis catch and give up this share of their speed. Call it after a step of `dt`.
    pub fn trip(&mut self, dt: f32, share: f32) {
        if self.tumble.is_none() {
            let mut t = Tumble::new(self.body.build(), self.skier.build.mass, &self.was, &self.now, dt);
            t.trip(share);
            self.tumble = Some(t);
        }
    }

    fn show(&mut self, dt: f32, wish: &Wish, land: &impl Land, cover: &Cover) {
        let s = &self.skier;
        let ride = Ride {
            at: s.at,
            up: s.up,
            legs: s.legs,
            velocity: s.velocity,
            ground: s.ground,
            yaw: s.yaw,
            edge: s.edge,
            load: s.load,
            sunk: s.sunk,
            turn: wish.turn,
            tuck: wish.tuck,
            flies: s.air > 0.05,
            // Bumps are skied with the feet together.
            close: f32::from(u8::from(s.skis == Skis::MOGUL)),
        };
        self.body.step(dt, &ride, |x, z| cover.top(land, x, z), &mut self.now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slope::{Moguls, Slope};

    const DT: f32 = 1.0 / 60.0;

    #[derive(Debug, Default)]
    struct Seen {
        /// Ankle out of the boot, metres; strain and of what; the fastest joint about the hips, m/s; and
        /// the hardest change of that, m/s2.
        boot: f32,
        pain: (f32, String),
        quick: (f32, String),
        jolt: (f32, String),
        under: f32,
        knee: f32,
        sets: usize,
    }

    fn watch(slope: Slope, skis: Skis, speed: f32, seconds: f32, wish: impl Fn(f32, &Skier) -> Wish) -> Seen {
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), skis, &slope, &cover, (0.0, 0.0), 0.0);
        r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * speed;
        let mut out = Seen::default();
        let mut was: Vec<(Vec3, Vec3)> = vec![];
        let mut set = [false; 2];
        for i in 0..(seconds / DT) as usize {
            let w = wish(i as f32 * DT, &r.skier);
            r.step(DT, &w, &slope, &mut cover);
            let names = &r.body.build().sk.names;
            let seen: Vec<Vec3> = r.now.body.pos.iter().map(|p| *p - r.skier.at).collect();
            let now: Vec<(Vec3, Vec3)> = seen.iter().enumerate().map(|(j, p)| (*p, was.get(j).map_or(Vec3::ZERO, |w| (*p - w.0) / DT))).collect();
            if i > 30 {
                for (j, ((_, v), (_, u))) in now.iter().zip(&was).enumerate() {
                    if v.length() > out.quick.0 {
                        out.quick = (v.length(), format!("{} {:.2}", names[j], i as f32 * DT));
                    }
                    let a = (*v - *u).length() / DT;
                    if a > out.jolt.0 {
                        out.jolt = (a, format!("{} {:.2}", names[j], i as f32 * DT));
                    }
                }
                let miss = r.body.misses(&r.now);
                out.boot = out.boot.max(miss[0]).max(miss[1]);
                let pain = r.body.strain(&r.now);
                if pain.0 > out.pain.0 {
                    out.pain = pain;
                }
                for (k, p) in r.now.poles.iter().enumerate() {
                    if !p.set {
                        out.under = out.under.max(cover.top(&slope, p.tip.x, p.tip.z) - p.tip.y);
                    }
                    out.sets += usize::from(p.set && !set[k]);
                    set[k] = p.set;
                }
                // The knee of the picture and the knee of the physics are one.
                let bend = r.body.knees(&r.now);
                out.knee = out.knee.max((0.5 * (bend[0] + bend[1]) - r.skier.knees()).abs());
            }
            was = now;
        }
        out
    }

    #[test]
    fn bodies_ski_without_pain() {
        let row = Moguls::FIELD;
        let runs = [
            ("groomed", watch(Slope::groomed(14.5), Skis::PISTE, 12.0, 10.0, |t, _| Wish { turn: (t * std::f32::consts::TAU / 3.0).cos(), ..Wish::default() })),
            ("moguls", watch(Slope::moguls(28.0), Skis::MOGUL, 6.0, 12.0, |_, s| row.ride(s, row.line(0.1), 6.0, 0.0))),
            ("powder", watch(Slope::powder(28.0), Skis::POWDER, 8.0, 8.0, |t, _| Wish { turn: (t * std::f32::consts::TAU / 2.6).cos(), ..Wish::default() })),
            ("tuck", watch(Slope::groomed(14.5), Skis::PISTE, 12.0, 4.0, |_, _| Wish { tuck: 1.0, ..Wish::default() })),
        ];
        for (name, s) in &runs {
            println!("{name}: {s:.2?}");
        }
        for (name, s) in &runs {
            assert!(s.boot < 0.05, "{name} out of the boot: {}", s.boot);
            // 1 is as far as a joint goes; a wrist may give a little for a moment at a pole plant.
            assert!(s.pain.0 < 1.2, "{name} hurts: {:?}", s.pain);
            // Nothing about the hips leaps from one picture to the next.
            assert!(s.quick.0 < 9.0, "{name} jerks: {:?}", s.quick);
            assert!(s.under < 0.2, "{name} has a pole {} m under the snow", s.under);
        }
    }
}

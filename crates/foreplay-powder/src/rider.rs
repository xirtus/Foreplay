// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A skier with a body: what the snow does to [`Skier`] is what [`Downhill`] shows.

use crate::ski::{Skier, Skis, Wish};
use crate::spray::{Cut, Limb};
use foreplay_motion::duo::Build;
use bevy_math::Vec3;
use foreplay_motion::rise::Rise;
use foreplay_motion::ski::{Downhill, Gap, Ride, Skiing};
use foreplay_motion::skeleton::Globals;
use foreplay_motion::tumble::{Soft, Tumble};
use foreplay_snow::cover::{Cover, Land, Plank, strength};

pub struct Rider {
    pub skier: Skier,
    pub body: Downhill,
    pub now: Skiing,
    /// While they have lost it.
    pub tumble: Option<Tumble>,
    /// Snow their legs and hips cut out of their way in the last step.
    pub cuts: Vec<Cut>,
    /// While they get up again.
    pub rise: Option<Rise>,
    was: Globals,
    /// What is left of the last pose while a new way to move takes over, 1 to 0.
    rest: Option<(f32, Result<Gap, Skiing>)>,
    /// 1 when they have just got up, 0 a while later.
    fresh: f32,
    /// Whether they go over by themselves when the snow stops them harder than anybody can stand.
    pub may_fall: bool,
    /// What the snow takes from them along the slope, as a share of gravity, over the last moment, and the
    /// speed it took.
    pub shaken: Vec3,
}

/// How hard the snow may stop somebody on skis along the slope before they go over it, as a share of gravity.
/// A guess, set above what our own skiers feel after a five metre drop like those that people ski out of.
const STANDS: f32 = 3.3;
/// Over which time that counts, seconds.
const MOMENT: f32 = 0.16;

/// What a part of a body meets at a place.
fn soft(land: &impl Land, cover: &Cover, p: Vec3) -> Soft {
    const E: f32 = 0.20;
    let c = cover.below(land, p.x, p.y, p.z);
    let top = |x: f32, z: f32| cover.below(land, x, p.y, z).top();
    let out = Vec3::new(top(p.x - E, p.z) - top(p.x + E, p.z), 2.0 * E, top(p.x, p.z - E) - top(p.x, p.z + E)).normalize();
    // Grains that nothing holds together roll out of the way: they carry a quarter of what bonded snow does. A guess; the
    // ground under them carries all.
    let loose = if p.y > c.bed + 0.05 { 1.0 - 0.75 * c.loose } else { 1.0 };
    Soft { top: c.top(), out, rho: c.rho, bears: c.push(p.y.min(c.top() - 0.01)) * loose, yields: 0.5 * strength(c.rho) * loose }
}

/// Whatever stops a body pushes back on the snow, and a roof over a crack has to bear all of it, over half the length
/// they lie on and as wide as they are.
fn lean(land: &impl Land, cover: &mut Cover, at: Vec3, gains: Vec3, mass: f32, (yaw, half): (f32, f32)) {
    if cover.hollow(land, at.x, at.z).is_none() || at.y < cover.column(land, at.x, at.z).bed {
        return;
    }
    let kn = mass * (gains.y + crate::ski::GRAVITY) * 1e-3;
    if kn > 0.0 {
        let p = Plank { x: at.x, z: at.z, along: (yaw.sin(), yaw.cos()), half, wide: 0.3 };
        cover.bears(land, &p, kn / (4.0 * p.half * p.wide));
    }
}

/// The way out of the slope at large, not of a hole somebody made in it.
fn at_large(land: &impl Land, p: Vec3) -> Vec3 {
    const E: f32 = 0.8;
    let top = |x: f32, z: f32| land.column(x, z).top();
    Vec3::new(top(p.x - E, p.z) - top(p.x + E, p.z), 2.0 * E, top(p.x, p.z - E) - top(p.x, p.z + E)).normalize()
}

impl Rider {
    /// Standing on the snow at a place, facing `yaw`, on these skis.
    pub fn new(build: Build, skis: Skis, land: &impl Land, cover: &Cover, (x, z): (f32, f32), yaw: f32) -> Self {
        let own = crate::ski::Build { size: build.size, ..Default::default() };
        let mut skier = Skier::new(land, cover, x, z, yaw).with(own, skis);
        skier.legs = 0.94 * own.size;
        skier.at.y = cover.top(land, x, z) + skier.legs;
        let mut rider = Self { skier, body: Downhill::new(build, yaw), now: Skiing::default(), tumble: None, cuts: vec![], rise: None, was: Globals::default(), rest: None, fresh: 0.0, may_fall: false, shaken: Vec3::ZERO };
        rider.show(1.0 / 60.0, &Wish::default(), land, cover);
        rider
    }

    pub fn step(&mut self, dt: f32, wish: &Wish, land: &impl Land, cover: &mut Cover) {
        self.cuts.clear();
        if let Some(t) = &mut self.tumble {
            let had = t.moves();
            t.step(dt, &|p| soft(land, cover, p));
            lean(land, cover, t.at(), (t.moves() - had) / dt, self.skier.build.mass, (0.0, 0.5));
            for h in &t.hits {
                let way = h.velocity.with_y(0.0).normalize_or(Vec3::Z);
                let half = h.wide + 0.5 * dt * h.velocity.with_y(0.0).length();
                // It packs no deeper than they are, or ten metres of powder would fall away under a hand.
                let kpa = h.kpa.min(cover.below(land, h.at.x, h.at.y, h.at.z).push(h.at.y));
                cover.press(land, &Plank { x: h.at.x, z: h.at.z, along: (way.x, way.z), half, wide: h.wide }, kpa);
            }
            let s = &mut self.skier;
            (s.at, s.velocity) = (t.at(), t.moves());
            (s.spray.0, s.burst.0, s.load, s.buried) = (0.0, 0.0, 0.0, cover.top(land, s.at.x, s.at.z) - s.at.y);
            t.show(&mut self.now);
            // Lying still, with both skis on, they get up after a moment.
            if t.still > 1.0 && t.worn() == [true; 2] {
                let r = Rise::new(self.body.build(), &self.now, at_large(land, self.now.body.pos[0]));
                // Somebody who moves about in a hole breaks its edges, and they fill it up.
                let way = Vec3::new(r.yaw.sin(), 0.0, r.yaw.cos());
                cover.loosen(land, &Plank { x: r.feet.x, z: r.feet.z, along: (way.x, way.z), half: 1.4, wide: 1.1 }, 1.0);
                self.rise = Some(r);
                self.tumble = None;
            }
            return;
        }
        if let Some(r) = &mut self.rise {
            let out = at_large(land, r.feet);
            cover.settle(land);
            // They tread it down where they stand, and it bears a hip and a hand the less it is trodden.
            r.step(dt, out, |x, z| cover.column(land, x, z).under(4.0), &mut self.now);
            for ski in &self.now.skis {
                let way = ski.turn * Vec3::Z;
                cover.press(land, &Plank { x: ski.at.x, z: ski.at.z, along: (way.x, way.z), half: 0.85, wide: 0.07 }, 4.0);
            }
            if r.stands() {
                // Both skis and what is between them, or they would have to climb out of their own hole.
                let way = Vec3::new(r.yaw.sin(), 0.0, r.yaw.cos());
                cover.tread(land, &Plank { x: r.feet.x, z: r.feet.z, along: (way.x, way.z), half: 0.85, wide: 0.20 }, r.feet.y, (-out.x / out.y, -out.z / out.y));
            }
            let s = &mut self.skier;
            (s.at, s.velocity, s.yaw, s.edge) = (self.now.body.pos[0], Vec3::ZERO, r.yaw, 0.0);
            (s.load, s.buried, s.air) = (1.0, 0.0, 0.0);
            if r.done() {
                s.stand(r.feet, r.legs(), r.yaw, out);
                self.body = Downhill::new(self.body.build().clone(), r.yaw);
                self.rest = Some((1.0, Err(self.now.clone())));
                self.rise = None;
                self.fresh = 1.0;
            }
            return;
        }
        self.was.clone_from(&self.now.body);
        // After a fall they let the skis run before they turn again.
        self.fresh = (self.fresh - dt / 4.0).max(0.0);
        let slow = (1.0 - self.skier.speed() / 7.0).clamp(0.0, 1.0);
        let wish = &Wish { turn: wish.turn * (1.0 - slow * (3.0 * self.fresh).min(1.0)), ..*wish };
        let had = self.skier.velocity;
        let stood = cover.falls.len();
        self.skier.step(dt, wish, land, cover);
        lean(land, cover, self.skier.at, (self.skier.velocity - had) / dt, self.skier.build.mass, (self.skier.yaw, 0.47 * self.skier.skis.length));
        let gone = cover.falls.len() - stood;
        self.show(dt, wish, land, cover);
        self.wade(dt, land, cover);
        if gone > 60 {
            // The roof of a crack has come down under their skis. The tips catch on its rim: their feet lose half of what
            // they had, a guess, and their head goes on.
            let mut t = Tumble::new(self.body.build(), self.skier.build.mass, &self.was, &self.now, dt);
            t.trip(0.5, Vec3::ZERO);
            self.tumble = Some(t);
            return;
        }
        let s = &self.skier;
        let took = (had - s.velocity) / (dt * crate::ski::GRAVITY);
        let took = if s.air > 0.0 { Vec3::ZERO } else { took - s.ground * took.dot(s.ground) };
        self.shaken += (took - self.shaken) * (dt / MOMENT).min(1.0);
        if self.may_fall && self.shaken.dot(had.normalize_or(Vec3::ZERO)) > STANDS {
            // The feet stay behind and the head goes on.
            let lost = self.shaken * (MOMENT * crate::ski::GRAVITY);
            let mut t = Tumble::new(self.body.build(), self.skier.build.mass, &self.was, &self.now, dt);
            t.trip(0.0, -lost);
            self.tumble = Some(t);
            self.shaken = Vec3::ZERO;
        }
    }

    /// Legs and hips that lie in snow nobody has cut yet, beside the trench of the skis, cut it themselves.
    fn wade(&mut self, dt: f32, land: &impl Land, cover: &mut Cover) {
        let v = self.skier.velocity;
        let fast = v.with_y(0.0).length();
        if fast < 1.0 {
            return;
        }
        let way = v.with_y(0.0) / fast;
        let g = &self.now.body;
        let find = |n: &str| self.body.build().sk.find(&[n]).map(|j| g.pos[j]);
        for side in ["Left", "Right"] {
            let [Some(hip), Some(knee), Some(foot)] = [format!("{side}Leg"), format!("{side}Shin"), format!("{side}Foot")].map(|n| find(&n)) else { return };
            for (p, wide) in [(hip, 0.10), (hip.lerp(knee, 0.4), 0.09), (hip.lerp(knee, 0.75), 0.08), (knee, 0.07), (knee.lerp(foot, 0.4), 0.06)] {
                let c = cover.column(land, p.x, p.z);
                let deep = c.top() - (p.y - 0.8 * wide);
                // Packed snow holds them up; it is not theirs to cut.
                if deep < 0.03 || c.rho > 250.0 || c.depth < 0.05 {
                    continue;
                }
                let half = (0.5 * fast * dt).max(0.6 * wide);
                let rho = c.rho;
                // By eye off film: half of it flies.
                let kg = cover.scrape(land, &Plank { x: p.x, z: p.z, along: (way.x, way.z), half, wide }, deep, if side == "Left" { 1.0 } else { -1.0 }, 0.5);
                if kg > 0.0 {
                    self.cuts.push(Cut { at: p.with_y(c.top()) + way * wide, velocity: v, kg, rho, wide: 2.0 * wide });
                }
            }
        }
    }

    /// What flying snow has to go round: all of them that is as thick as an arm.
    #[must_use]
    pub fn limbs(&self) -> Vec<Limb> {
        let size = self.body.build().size;
        let at = |n: &str| self.body.build().sk.find(&[n]).map(|j| self.now.body.pos[j]);
        let mut all = vec![];
        let mut bar = |a: Option<Vec3>, b: Option<Vec3>, thick: f32| {
            if let (Some(a), Some(b)) = (a, b) {
                all.push(Limb { ends: [a, b], thick: thick * size, velocity: self.skier.velocity });
            }
        };
        let (hips, neck, head) = (at("Hips"), at("Neck1"), at("Head"));
        bar(hips, neck, 0.15);
        bar(neck, head.map(|h| h + (h - neck.unwrap_or(h)).normalize_or(Vec3::Y) * 0.10), 0.12);
        for side in ["Left", "Right"] {
            let part = |n: &str| at(&format!("{side}{n}"));
            bar(part("Leg"), part("Shin"), 0.085);
            bar(part("Shin"), part("Foot"), 0.065);
            bar(part("Arm"), part("ForeArm"), 0.055);
            bar(part("ForeArm"), part("Hand"), 0.05);
        }
        all
    }

    /// They lose it: their skis catch and give up this share of their speed, or slip away to the outside of the
    /// turn, m/s. Call it after a step of `dt`.
    pub fn trip(&mut self, dt: f32, share: f32, slips: f32) {
        if self.tumble.is_none() {
            let mut t = Tumble::new(self.body.build(), self.skier.build.mass, &self.was, &self.now, dt);
            let (_, left) = self.skier.axes();
            t.trip(share, left * (-self.skier.edge.signum() * slips));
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
            yaw: s.yaw + s.turned,
            skis: s.skis.length,
            // The other way round their left is where their right was.
            edge: s.edge * s.turned.cos() + 0.30 * s.turned.sin(),
            load: s.load,
            sunk: s.sunk,
            turn: wish.turn * s.turned.cos(),
            shoves: s.shoves,
            tuck: wish.tuck.min(1.0),
            stops: if s.turned == 0.0 { wish.hard() * ((s.edge.abs() - 0.45) / 0.25).clamp(0.0, 1.0) * ((s.speed() - 0.6) / 1.5).clamp(0.0, 1.0) } else { 0.0 },
            flies: s.air > 0.05,
            flight: if s.air > 0.0 { [s.air, s.lands] } else if s.leaves < 0.2 { [-s.leaves, 1.4] } else { [-9.0, 0.0] },
            tall: s.tall,
            lands: s.landing,
            trick: wish.trick,
            // Bumps are skied with the feet together.
            close: f32::from(u8::from(s.skis == Skis::MOGUL)),
            waits: wish.waits,
        };
        self.body.step(dt, &ride, |x, z| cover.top(land, x, z), &mut self.now);
        if let Some((left, was)) = &mut self.rest {
            if let Err(last) = was {
                *was = Ok(self.body.gap(&self.now, last));
            }
            *left -= dt / 0.7;
            if let (true, Ok(was)) = (*left > 0.0, &*was) {
                let w = *left * *left * (3.0 - 2.0 * *left);
                self.body.fade(&mut self.now, was, w);
            } else {
                self.rest = None;
            }
        }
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
            // Into soft snow it goes about as deep as the skis before it stands, and they push a bank up over it.
            assert!(s.under < if *name == "powder" { 0.6 } else { 0.15 }, "{name} has a pole {} m under the snow", s.under);
        }
    }

    /// In deep light snow the legs plough up what lies beside the trench. It flies higher than the hips, and
    /// none of it goes through them.
    #[test]
    fn powder_goes_over_them() {
        use crate::spray::{ROLLS, Spray};
        let slope = Slope::new(36.0, 2.4, 58.0);
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::POWDER, &slope, &cover, (0.0, 0.0), 0.0);
        r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 7.0;
        let mut spray = Spray::new(100_000);
        let (mut cut, mut high, mut inside, mut all) = (0.0, 0, 0, 0);
        for i in 0..300 {
            let t = i as f32 * DT;
            r.step(DT, &Wish { turn: (t * std::f32::consts::TAU / 2.6).cos(), ..Wish::default() }, &slope, &mut cover);
            cut += r.cuts.iter().map(|c| c.kg).sum::<f32>();
            spray.throw(&r.skier, 0.002);
            spray.wade(&r.cuts, 0.002);
            spray.limbs = r.limbs();
            let limbs = spray.limbs.clone();
            spray.step(DT, |x, z| cover.top(&slope, x, z));
            if t > 1.0 {
                for c in spray.clumps.iter().filter(|c| c.at.distance(r.skier.at) < 1.2 && c.size < ROLLS) {
                    all += 1;
                    high += usize::from(c.at.y > r.skier.at.y + 0.2);
                    inside += usize::from(limbs.iter().any(|l| {
                        let way = l.ends[1] - l.ends[0];
                        let near = l.ends[0] + way * ((c.at - l.ends[0]).dot(way) / way.length_squared()).clamp(0.0, 1.0);
                        c.at.distance(near) < 0.7 * l.thick
                    }));
                }
            }
        }
        println!("cut {cut:.1} kg, {all} near them, {high} over the belt, {inside} in them");
        assert!(cut > 5.0 && cut < 200.0);
        assert!(high * 10 > all, "it stays low");
        assert!(inside * 50 < all, "it goes through them");
    }

    /// Two who stand across the hill and talk: they stay where they are, their poles stand in the snow, and
    /// nothing about them leaps when they change over.
    #[test]
    fn they_stand_about() {
        use foreplay_motion::lounge::Waits;
        let slope = Slope::groomed(14.5);
        for yaw in [1.5f32, -1.3] {
            let mut cover = Cover::new(0.05);
            let mut r = Rider::new(Build::plain(1.78), Skis::PISTE, &slope, &cover, (0.0, 0.0), yaw);
            let from = r.skier.at;
            let friend = from + Vec3::new(0.4, 0.5, 1.9);
            let (mut stood, mut n, mut quick, mut jolt) = (0, 0, (0.0f32, 0.0), (0.0f32, 0.0));
            let (mut was, mut fast): (Option<Vec<Vec3>>, Option<Vec<Vec3>>) = (None, None);
            let mut pain = (0.0, String::new());
            for i in 0..(60.0 / DT) as usize {
                let t = i as f32 * DT;
                let waits = Some(Waits { looks: friend, talks: (t / 6.0) as usize % 2 == 1 });
                r.step(DT, &Wish { brake: 1.0, waits, ..Wish::default() }, &slope, &mut cover);
                let speed: Option<Vec<Vec3>> = was.as_ref().map(|w| r.now.body.pos.iter().zip(w).map(|(a, b)| (*a - *b) / DT).collect());
                if let (Some(v), Some(u), true) = (&speed, &fast, t > 2.0) {
                    for (a, b) in v.iter().zip(u) {
                        quick = if a.length() > quick.0 { (a.length(), t) } else { quick };
                        jolt = if (*a - *b).length() / DT > jolt.0 { ((*a - *b).length() / DT, t) } else { jolt };
                    }
                    n += 2;
                    stood += r.now.poles.iter().filter(|p| p.set).count();
                    let p = r.body.strain(&r.now);
                    pain = if p.0 > pain.0 { p } else { pain };
                }
                was = Some(r.now.body.pos.clone());
                fast = speed;
            }
            let share = stood as f32 / n as f32;
            println!("legs {:.2}, knees {:.2?}", r.skier.legs, r.body.knees(&r.now));
            println!("yaw {yaw}: moved {:.3} m, poles stand {share:.2}, quickest {quick:.2?}, jolt {jolt:.0?}, pain {pain:.2?}", (r.skier.at - from).length());
            assert!((r.skier.at - from).with_y(0.0).length() < 0.25);
            assert!(share > 0.6);
            assert!(quick.0 < 4.0 && pain.0 < 1.2);
        }
    }

    /// Sliding to a stop they lie back against it as on film, one hand low and one over the head, and then stand.
    #[test]
    fn a_stop_is_laid_into() {
        let slope = Slope::groomed(14.5);
        let wish = |t: f32, _: &Skier| Wish { brake: f32::from(u8::from(t > 1.0)), ..Wish::default() };
        let seen = watch(slope, Skis::PISTE, 12.0, 6.0, wish);
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::PISTE, &slope, &cover, (0.0, 0.0), 0.0);
        r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 12.0;
        let (mut lean, mut hands, mut stood) = (0.0f32, 0.0f32, 9.0f32);
        for i in 0..360 {
            let t = i as f32 * DT;
            r.step(DT, &wish(t, &r.skier), &slope, &mut cover);
            lean = lean.max(r.skier.up.angle_between(r.skier.ground).to_degrees());
            if t > 1.0 && i % 12 == 0 {
                println!("{t:.1} {:.1} m/s, yaw {:.2}, edge {:.2}, legs {:.2}", r.skier.speed(), r.skier.yaw, r.skier.edge, r.skier.legs);
            }
            let sk = &r.body.build().sk;
            let high = |n: &str| r.now.body.pos[sk.find(&[n]).expect("a joint")].y;
            hands = hands.max(high("LeftHand").max(high("RightHand")) - high("Head"));
            if r.skier.speed() > 0.6 {
                stood = t - 1.0;
            }
        }
        let still = r.skier.up.angle_between(Vec3::Y).to_degrees();
        println!("stops in {stood:.2} s, leans {lean:.0} degrees, a hand {hands:.2} m over the neck, then {still:.0} degrees; {seen:.2?}");
        assert!((1.2..3.0).contains(&stood), "{stood}");
        assert!((38.0..56.0).contains(&lean), "{lean}");
        assert!(hands > 0.1, "{hands}");
        assert!(still < 15.0, "{still}");
        assert!(seen.pain.0 < 1.2 && seen.quick.0 < 9.0 && seen.boot < 0.05, "{seen:?}");
    }

    /// Off a jump, a filmed backflip lasts as long as on film, and they ski on from it.
    #[test]
    fn a_filmed_trick_fits_the_jump() {
        use foreplay_motion::trick::{BACK_FULL, IRON_CROSS, SPIN_GRAB};
        for trick in [&BACK_FULL, &IRON_CROSS, &SPIN_GRAB] {
            let slope = Slope { kicker: Some(crate::slope::Kicker::booter(0.0, 9.0)), ..Slope::new(28.0, 1.2, 220.0) };
            let mut cover = Cover::new(0.05);
            let mut r = Rider::new(Build::plain(1.78), Skis::MOGUL, &slope, &cover, (0.0, 0.0), 0.0);
            // Two and a half turns take a longer flight.
            let (runs, long) = if trick.back { (11.5, 1.9..2.5) } else { (6.0, 1.45..1.85) };
            r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * runs;
            let hips = r.body.build().sk.find(&["Hips"]).expect("hips");
            let (mut air, mut over, mut off, mut quick, mut was) = (0.0f32, false, 0.0f32, 0.0f32, vec![]);
            for i in 0..(4.0 / DT) as usize {
                let s = &r.skier;
                let pop = if s.air > 0.0 || s.at.z > 9.4 {
                    0.0
                } else if s.at.z + 0.12 * s.velocity.z > 9.0 {
                    1.0
                } else if s.at.z > 5.0 {
                    0.33
                } else {
                    0.0
                };
                r.step(DT, &Wish { pop, trick: Some((trick, false)), ..Wish::default() }, &slope, &mut cover);
                air = air.max(r.skier.air);
                over |= (r.now.body.rot[hips] * Vec3::Y).y < -0.8;
                assert!(r.tumble.is_none(), "they fell at {:.2} s", i as f32 * DT);
                // Nothing leaps into place as they leave the snow.
                let seen: Vec<Vec3> = r.now.body.pos.iter().map(|p| r.now.body.rot[hips].inverse() * (*p - r.now.body.pos[hips])).collect();
                quick = seen.iter().zip(&was).map(|(a, b): (&Vec3, &Vec3)| a.distance(*b) / DT).fold(quick, f32::max);
                was = seen;
                // Knees bend as far as on film.
                let s = &r.skier;
                if s.air > 0.3 && s.lands > 0.1 {
                    let film = trick.at(s.air / (s.air + s.lands), false).sides;
                    for (k, bend) in r.body.knees(&r.now).into_iter().enumerate() {
                        let hip = Vec3::X * if k == 0 { 0.1 } else { -0.1 };
                        off = off.max((bend - (film[k].knee - hip).angle_between(film[k].ankle - film[k].knee)).abs().to_degrees());
                    }
                }
            }
            // A leg is never locked: that alone is 14 degrees.
            assert!(off < 16.0, "knees {off} degrees off the film");
            assert!(quick < 12.0, "a joint goes {quick} m/s");
            println!("quickest {quick:.1} m/s, knees {off:.0} degrees off the film, air {air:.2} s, on at {:.1} m/s", r.skier.speed());
            assert!(long.contains(&air), "{air} s in the air");
            assert!((over || trick.back) && (r.now.body.rot[hips] * Vec3::Y).y > 0.6 && r.skier.speed() > 8.0);
        }
    }

    #[test]
    fn who_falls_gets_up_and_skis_on() {
        let falls = [(110.0, 4.0, 40, 2.0), (110.0, 3.0, 50, 2.0), (95.0, 4.0, 40, 1.5), (130.0, 4.0, 30, 2.0)];
        let up = falls.into_iter().filter(|(rho, speed, when, slips)| falls_and_rises(*rho, *speed, *when, *slips, 8.5)).count();
        // Of 240 slow falls four took a ski off.
        assert!(up >= 3, "slow falls took their skis off");
    }

    fn falls_and_rises(rho: f32, speed: f32, when: usize, slips: f32, most: f32) -> bool {
        let slope = Slope::new(26.0, 2.4, rho);
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::POWDER, &slope, &cover, (0.0, 0.0), 0.0);
        r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * speed;
        let mut rolled = false;
        let (mut was, mut pain, mut quick, mut boot, mut up) = (vec![], (0.0, String::new(), 0.0), (0.0f32, String::new(), 0.0), 0.0f32, None);
        for i in 0..(16.0 / DT) as usize {
            let t = i as f32 * DT;
            let before = (r.tumble.is_some(), r.rise.as_ref().map(|r| r.clock));
            // Back on their feet they let the skis run down the hill first, as anybody does, and then turn.
            let turn = if up.is_some() && r.skier.speed() < 4.0 { (-2.0 * r.skier.yaw).clamp(-1.0, 1.0) } else { (t * std::f32::consts::TAU / 2.6).cos() };
            // Out of the hole they made they push themselves.
            let shove = f32::from(u8::from(up.is_some() && r.skier.speed() < 2.0));
            r.step(DT, &Wish { turn, shove, ..Wish::default() }, &slope, &mut cover);
            if i == when {
                r.trip(DT, 0.0, slips);
            }
            rolled |= r.rise.as_ref().is_some_and(Rise::rolls);
            if r.tumble.as_ref().is_some_and(|t| t.worn() != [true; 2]) {
                // A binding that opens may do so; that is another story.
                println!("lost a ski");
                return false;
            }
            if r.rise.is_some() || before.1.is_some() || (up.is_some() && t - up.unwrap_or(t) < 1.0) {
                let now = r.now.body.pos.clone();
                for (j, (a, b)) in now.iter().zip(&was).enumerate() {
                    let v = a.distance(*b) / DT;
                    if v > quick.0 {
                        quick = (v, r.body.build().sk.names[j].clone(), t);
                    }
                }
                let hurts = r.body.strain(&r.now);
                if hurts.0 > pain.0 {
                    pain = (hurts.0, hurts.1, t);
                }
                let m = r.body.misses(&r.now);
                boot = boot.max(m[0]).max(m[1]);
            }
            if before.1.is_some() && r.rise.is_none() {
                up = Some(t);
            }
            was = r.now.body.pos.clone();
        }
        println!("{} up at {up:?}, hurts {pain:.2?}, fastest {quick:.1?}, out of the boot {boot:.3}, on at {:.1} m/s", if rolled { "rolled" } else { "sat" }, r.skier.speed());
        assert!(up.is_some() && r.skier.speed() > 5.0, "they stay down");
        assert!(quick.0 < most, "jerks: {quick:?}");
        assert!(pain.0 < 1.4, "hurts: {pain:?}");
        assert!(boot < 0.04, "out of the boot");
        true
    }

    /// Deep in snow without any speed they push themselves off with both poles, and nothing hurts.
    #[test]
    fn who_is_stuck_pushes_off() {
        let slope = Slope::new(12.0, 2.6, 70.0);
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::POWDER, &slope, &cover, (0.0, 0.0), 0.0);
        r.skier.velocity = Vec3::ZERO;
        let (mut pain, mut miss) = ((0.0, String::new(), 0.0), 0.0f32);
        for i in 0..480 {
            let wish = Wish { shove: f32::from(u8::from(r.skier.speed() < 1.6)), ..Wish::default() };
            r.step(DT, &wish, &slope, &mut cover);
            let (p, who) = r.body.strain(&r.now);
            if p > pain.0 {
                pain = (p, who, i as f32 * DT);
            }
            miss = miss.max(r.body.misses(&r.now)[0]);
            if i % 12 == 0 && i < 240 {
                println!("{:.1} {:.2} m/s z {:.2} sunk {:.2} legs {:.2} load {:.2} shoves {:.2} sets {:?} hurts {p:.1}", i as f32 * DT, r.skier.speed(), r.skier.at.z, r.skier.sunk, r.skier.legs, r.skier.load, r.skier.shoves, r.now.poles.map(|p| p.set));
            }
        }
        println!("{:.1} m in 8 s, {:.1} m/s, hurts {pain:.2?}", r.skier.at.z, r.skier.speed());
        assert!(r.skier.at.z > 5.0 && pain.0 < 1.3 && miss < 0.04, "{} {pain:?} {miss}", r.skier.at.z);
    }

    /// Off five metres onto a steep slope they ski on, off the same rock onto flat ground far below they do not.
    #[test]
    fn only_a_brutal_landing_throws_them() {
        for (steep, high, falls) in [(34.0, 5.0, false), (16.0, 16.0, true)] {
            let slope = Slope { cliff: Some([12.0, high]), ..Slope::new(steep, 2.6, 70.0) };
            let mut cover = Cover::new(0.05);
            let mut r = Rider::new(Build::plain(1.78), Skis::POWDER, &slope, &cover, (0.0, 0.0), 0.0);
            r.may_fall = true;
            r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 9.0;
            let (mut fell, mut most) = (false, 0.0f32);
            for _ in 0..300 {
                r.step(DT, &Wish::default(), &slope, &mut cover);
                fell |= r.tumble.is_some();
                most = most.max(r.shaken.length());
            }
            println!("{high} m onto {steep} degrees: shaken {most:.1}, fell {fell}");
            assert_eq!(fell, falls);
        }
    }

    /// Off a rock band the whole body moves: arms wide, one high, wide again, and nothing hurts or jerks.
    #[test]
    fn a_long_flight_is_not_stiff() {
        let slope = Slope { cliff: Some([12.0, 5.0]), ..Slope::new(34.0, 2.6, 70.0) };
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::POWDER, &slope, &cover, (0.0, 0.0), 0.0);
        r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 8.5;
        let sk = r.body.build().sk.clone();
        let j = |n: &str| sk.find(&[n]).expect("a joint");
        let sides = ["Left", "Right"].map(|s| (j(&format!("{s}Arm")), j(&format!("{s}Hand"))));
        let (mut wide, mut high, mut pain, mut quick, mut was) = (0.0f32, 0.0f32, (0.0, String::new(), 0.0), (0.0f32, String::new(), 0.0), vec![]);
        for i in 0..200 {
            r.step(DT, &Wish::default(), &slope, &mut cover);
            let s = &r.skier;
            let seen: Vec<Vec3> = r.now.body.pos.iter().map(|p| *p - s.at).collect();
            if s.air > 0.0 || s.leaves < 0.9 {
                let hands = sides.map(|(a, h)| seen[h] - seen[a]);
                wide = wide.max(hands[0].x.min(-hands[1].x));
                high = high.max(hands[0].y.max(hands[1].y));
                let hurts = r.body.strain(&r.now);
                if hurts.0 > pain.0 {
                    pain = (hurts.0, hurts.1.clone(), i as f32 * DT);
                }
                for (k, (a, b)) in seen.iter().zip(&was).enumerate() {
                    let v = Vec3::distance(*a, *b) / DT;
                    if v > quick.0 {
                        quick = (v, sk.names[k].clone(), i as f32 * DT);
                    }
                }
                if i % 4 == 0 {
                    println!("{:.2} sunk {:.2} at {:.2} v {:.1} load {:.2} air {:.2} lands {:.2} leaves {:.2} legs {:.2} hands {:.2?} hurts {:.1} {}", i as f32 * DT, s.sunk, s.at.y, s.velocity.y, s.load, s.air, s.lands, s.leaves, s.legs, hands, hurts.0, hurts.1);
                }
            }
            was = seen;
        }
        println!("wide {wide:.2}, high {high:.2}, hurts {pain:.2?}, fastest {quick:.1?}");
        assert!(wide > 0.35 && high > 0.25, "stiff: {wide} {high}");
        assert!(pain.0 < 1.3 && quick.0 < 9.0, "{pain:?} {quick:?}");
    }

    /// Slowly off a shelf they stay long and both arms go up over the shoulders, as on film.
    #[test]
    fn off_a_shelf_the_arms_go_up() {
        let slope = Slope { cliff: Some([3.0, 2.5]), ..Slope::new(34.0, 2.6, 70.0) };
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::POWDER, &slope, &cover, (0.0, 0.0), 0.0);
        r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 1.0;
        let sk = r.body.build().sk.clone();
        let j = |n: &str| sk.find(&[n]).expect("a joint");
        let sides = ["Left", "Right"].map(|s| (j(&format!("{s}Arm")), j(&format!("{s}Hand"))));
        let (mut high, mut pain, mut quick, mut was) = (0.0f32, (0.0, String::new()), (0.0f32, String::new()), vec![]);
        for i in 0..190 {
            r.step(DT, &Wish::default(), &slope, &mut cover);
            let s = &r.skier;
            let seen: Vec<Vec3> = r.now.body.pos.iter().map(|p| *p - s.at).collect();
            let hands = sides.map(|(a, h)| seen[h] - seen[a]);
            high = high.max(hands[0].y.min(hands[1].y));
            let hurts = r.body.strain(&r.now);
            if hurts.0 > pain.0 {
                pain = hurts;
            }
            for (k, (a, b)) in seen.iter().zip(&was).enumerate() {
                let v = Vec3::distance(*a, *b) / DT;
                if v > quick.0 {
                    quick = (v, sk.names[k].clone());
                }
            }
            if i % 4 == 0 {
                println!("{:.2} z {:.2} top {:.2} rel {:.2} v {:.1} air {:.2} lands {:.2} leaves {:.2} tall {:.1} legs {:.2} sunk {:.2} hands {hands:.2?}", i as f32 * DT, s.at.z, slope.column(s.at.x, s.at.z).top() + slope.fall * s.at.z, s.at.y - slope.column(s.at.x, s.at.z).top(), s.velocity.length(), s.air, s.lands, s.leaves, s.tall, s.legs, s.sunk);
            }
            was = seen;
        }
        println!("shelf: high {high:.2}, hurts {pain:.2?}, fastest {quick:.1?}");
        assert!(high > 0.18, "arms stay down: {high}");
        assert!(pain.0 < 1.3 && quick.0 < 9.0, "{pain:?} {quick:?}");
    }

    /// Over the rollers of a ski cross course the legs take it all, as on film: knees go from 50 to 110 degrees
    /// and back in 0.6 s, the chest folds as they go down, and the head keeps its way.
    #[test]
    fn rollers_are_swallowed() {
        let slope = Slope { rollers: Some([10.0, 90.0, 8.6, 0.42]), ..Slope::groomed(12.0) };
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::PISTE, &slope, &cover, (0.0, 0.0), 0.0);
        r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 14.5;
        let (mut knees, mut hips, mut air) = ((9.0f32, 0.0f32), (9.0f32, -9.0f32), 0.0f32);
        while r.skier.at.z < 80.0 {
            r.step(DT, &Wish::default(), &slope, &mut cover);
            let s = &r.skier;
            let over = s.at.y + slope.fall * s.at.z;
            if s.at.z > 24.0 {
                let k = r.body.knees(&r.now);
                knees = (knees.0.min(k[0]), knees.1.max(k[0]));
                hips = (hips.0.min(over), hips.1.max(over));
                air = air.max(s.air);
            }
        }
        println!("rollers: knees {:.0} to {:.0}, hips move {:.2} m, air {air:.2} s", knees.0.to_degrees(), knees.1.to_degrees(), hips.1 - hips.0);
        assert!(knees.0 < 1.0 && knees.1 > 1.7, "stiff knees {knees:?}");
        assert!(hips.1 - hips.0 < 0.30 && air < 0.1, "thrown about: {hips:?}, {air} s of air");
    }

    /// Rollers too high for their legs throw them off, and both arms fly up over the shoulders and are back within
    /// half a second, as on film.
    #[test]
    fn a_big_roller_throws_the_arms_up() {
        let slope = Slope { rollers: Some([10.0, 90.0, 8.6, 0.72]), ..Slope::groomed(12.0) };
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::PISTE, &slope, &cover, (0.0, 0.0), 0.0);
        r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 14.5;
        let sk = r.body.build().sk.clone();
        let j = |n: &str| sk.find(&[n]).expect("a joint");
        let sides = ["Left", "Right"].map(|s| (j(&format!("{s}Arm")), j(&format!("{s}Hand"))));
        let (mut high, mut long, mut quick, mut was, mut pain) = (-9.0f32, 0, 0.0f32, None, 0.0f32);
        while r.skier.at.z < 80.0 {
            r.step(DT, &Wish::default(), &slope, &mut cover);
            let hands = sides.map(|(a, h)| (r.now.body.pos[h] - r.now.body.pos[a]).y);
            pain = pain.max(r.body.strain(&r.now).0);
            high = high.max(hands[0].min(hands[1]));
            long += i32::from(hands[0] > 0.0);
            if let Some(w) = was.replace(hands) {
                quick = quick.max((hands[0] - w[0]).abs().max((hands[1] - w[1]).abs()) / DT);
            }
        }
        println!("thrown: hands {high:.2} over the shoulders, {:.2} s up there, {quick:.1} m/s, hurts {pain:.2}", long as f32 * DT);
        assert!(high > 0.1 && long > 5 && quick < 7.0 && pain < 1.3);
    }

    /// A pole that comes out of deep snow after a turn swings free, and no wrist whips it round.
    #[test]
    fn poles_swing_out_of_deep_snow() {
        let slope = Slope::new(26.0, 2.4, 70.0);
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::POWDER, &slope, &cover, (0.0, 0.0), 0.0);
        r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 4.0;
        let way = |r: &Rider| r.now.poles.map(|p| (p.tip - p.top).normalize());
        let (mut was, mut quick) = (None, 0.0f32);
        for i in 0..(12.0 / DT) as usize {
            let turn = (i as f32 * DT * std::f32::consts::TAU / 2.6).cos();
            r.step(DT, &Wish { turn, ..Wish::default() }, &slope, &mut cover);
            let now = way(&r);
            if let Some(w) = was.replace(now) {
                let w: [Vec3; 2] = w;
                quick = (0..2).map(|k| now[k].angle_between(w[k]) / DT).fold(quick, f32::max);
            }
        }
        println!("poles swing {quick:.1} radians a second at most");
        assert!(quick < 17.0, "{quick}");
    }

    /// However they lie, no joint leaps or hurts on the way back to skiing.
    #[test]
    fn many_falls_end_well() {
        let falls: Vec<(usize, f32)> = (28..54).step_by(2).flat_map(|when| [(when, 110.0), (when, 95.0)]).collect();
        std::thread::scope(|s| {
            for some in falls.chunks(7) {
                s.spawn(move || {
                    for (when, rho) in some {
                        println!("trips after {when} steps on snow of {rho}");
                        falls_and_rises(*rho, 4.0, *when, if *rho > 100.0 { 2.0 } else { 1.5 }, 10.0);
                    }
                });
            }
        });
    }

    /// Slowly off a rock and fast off another: the tails never go through the edge nor the face behind them.
    #[test]
    fn tails_stay_out_of_the_rock() {
        for (edge, high, fast) in [(3.0, 2.5, 1.0), (1.8, 2.0, 3.2), (9.0, 5.0, 6.0)] {
            let slope = Slope { cliff: Some([edge, high]), ..Slope::new(34.0, 2.6, 70.0) };
            let mut cover = Cover::new(0.05);
            let mut r = Rider::new(Build::plain(1.78), Skis::POWDER, &slope, &cover, (0.0, 0.0), 0.0);
            r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * fast;
            let (mut worst, mut flies) = ((0.0f32, 0.0), 0.0f32);
            for i in 0..300 {
                r.step(DT, &Wish::default(), &slope, &mut cover);
                flies = flies.max(r.skier.air);
                if r.skier.air < 0.1 {
                    continue;
                }
                for ski in &r.now.skis {
                    for s in [-0.5, -0.35, -0.2] {
                        let p = ski.at + ski.turn * Vec3::Z * (s * r.skier.skis.length);
                        let c = slope.column(p.x, p.z);
                        // Snow lets a ski through, rock does not.
                        let deep = c.top() - c.depth - p.y;
                        if deep > worst.0 {
                            worst = (deep, i as f32 * DT);
                        }
                    }
                }
            }
            println!("{high} m at {fast} m/s: flies {flies:.2} s, a tail {:.2} m in the rock after {:.2} s", worst.0, worst.1);
            assert!(flies > 0.3, "no jump: {flies}");
            assert!(worst.0 < 0.08, "{worst:?}");
        }
    }

    /// From wall to wall in a halfpipe.
    #[test]
    fn a_halfpipe_is_ridden() {
        let pipe = crate::slope::Pipe::BIG;
        let slope = Slope { pipe: Some(pipe), ..Slope::groomed(18.0) };
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::PISTE, &slope, &cover, (0.0, 0.0), 0.5);
        r.skier.velocity = Vec3::new(0.5, -slope.fall, 0.9).normalize() * 9.0;
        let mut side = 1.0;
        let (mut highest, mut stands, mut pain, mut flies, mut walls) = ([0.0f32; 2], 0.0f32, (0.0, String::new(), 0.0), 0.0f32, 0);
        for i in 0..600 {
            let was = side;
            let w = pipe.ride(&r.skier, &mut side);
            walls += usize::from(was != side);
            r.step(DT, &w, &slope, &mut cover);
            let s = &r.skier;
            let k = usize::from(s.at.x < 0.0);
            highest[k] = highest[k].max(pipe.at(s.feet().x));
            stands = stands.max(s.up.x.abs());
            flies = flies.max(s.air);
            let hurts = r.body.strain(&r.now);
            if hurts.0 > pain.0 {
                pain = (hurts.0, hurts.1, i as f32 * DT);
            }
        }
        println!("up to {highest:.1?} m, leans {stands:.2}, {walls} walls, flies {flies:.2} s, hurts {pain:.2?}");
        assert!(highest[0] > 4.0 && highest[1] > 4.0 && walls >= 3, "{highest:?} {walls}");
        // On film the body stands square to the wall up there.
        assert!(stands > 0.8, "upright on a wall: {stands}");
        assert!(pain.0 < 1.5, "{pain:?}");
    }

    /// Getting up after a fall starts from rest: carried-over leg/ski rates and flags from before the fall must not leak back onto skis.
    #[test]
    fn rising_clears_pre_fall_skier_state() {
        let slope = Slope::new(26.0, 2.4, 110.0);
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::POWDER, &slope, &cover, (0.0, 0.0), 0.0);
        r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 4.0;
        for i in 0..40 {
            let turn = (i as f32 * DT * std::f32::consts::TAU / 2.6).cos();
            r.step(DT, &Wish { turn, ..Wish::default() }, &slope, &mut cover);
        }
        let (swings, folds) = r.skier.rates();
        assert!(swings.abs() > 0.01 || folds.abs() > 0.01, "expected non-zero pre-fall rates: ({swings}, {folds})");
        r.skier.turned = 0.5;
        r.skier.shoves = 0.3;
        r.trip(DT, 0.0, 2.0);
        for _ in 0..(16.0 / DT) as usize {
            let was_rising = r.rise.is_some();
            r.step(DT, &Wish::default(), &slope, &mut cover);
            if was_rising && r.rise.is_none() {
                break;
            }
        }
        assert!(r.tumble.is_none() && r.rise.is_none(), "never finished getting up");
        assert_eq!(r.skier.rates(), (0.0, 0.0), "carried-over rates leaked across rise");
        assert_eq!(r.skier.turned, 0.0, "carried-over turned leaked across rise");
        assert_eq!(r.skier.shoves, 0.0, "carried-over shoves leaked across rise");
        assert_eq!(r.skier.sunk, 0.0, "carried-over sunk leaked across rise");
        assert_eq!(r.skier.works(), 0.0, "carried-over works leaked across rise");
    }
}

// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Birds of the bay. Pelicans ride the air over the crest in a line, terns fall
//! on fish in front of the wave, gulls and a frigatebird hang on the wind, and
//! others sit on the water until the surfer comes too near. The birds and how
//! they fly are Fauna's; only what they want is chosen here.

use crate::between::Between;
use crate::look::{AIR_EYES, Bone, Corner, EACH, Herd, Hung, packed};
use crate::sight::see;
use crate::pod::Splash;
use crate::wave::Wave;
use bevy_math::Vec3;
use foreplay_fauna::seabird::Kind;
use foreplay_fauna::seabird_life::{Doing, Life, News, Wish};
use foreplay_motion::animal::wind::{CALM, Wind};
use foreplay_fauna::{Body, cormorant, frigatebird, gull, pelican, tern};

/// The wind of the bay, as its ripples show it: a moderate one that blows to
/// the beach and a bit along it.
const WIND: Wind = Wind { blows: Vec3::new(1.6, 0.0, 6.0), ..CALM };

/// Feathers and glassy eyes, for the picture.
const DRY: f32 = 4.0;
/// Horn and naked skin have a dull shine.
const HORN: f32 = 2.0;
/// From here on a bird is drawn with fewer feathers (m).
const FAR: f32 = 16.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// So many places behind the first of the line.
    Line(usize),
    Wheel,
    Fisher,
    Sitter,
}

#[derive(Clone, Debug)]
struct Bird {
    life: Life,
    part: Part,
    own: f32,
    kind: usize,
    /// When it does the next thing.
    next: f32,
    seen: Between,
}

/// One kind of bird: flying and sitting, each from near and from far.
struct Dress {
    bodies: [Body; 4],
}

#[allow(missing_debug_implementations)]
pub struct Flock {
    all: Vec<Bird>,
    dress: Vec<Dress>,
}

fn kinds() -> [&'static Kind; 5] {
    [&pelican::CALIFORNIAN, &gull::WESTERN, &tern::ELEGANT, &frigatebird::MAGNIFICENT, &cormorant::DOUBLE_CRESTED]
}

fn luck(a: f32, b: f32) -> f32 {
    ((a * 127.1 + b * 311.7).sin() * 43_758.547).rem_euclid(1.0)
}

/// The top of the wave at `x`, where the wind comes up over it.
fn crest(w: &Wave, x: f32, t: f32) -> Vec3 {
    let mut top = Vec3::new(x, f32::MIN, 0.0);
    for r in (0..crate::sheet::RUNGS).step_by(4) {
        let p = w.point(x, r as f32, t);
        if p.y > top.y {
            top = p;
        }
    }
    top
}

impl Flock {
    /// The birds round the curl as it is at `t`.
    #[must_use]
    pub fn new(w: &Wave, t: f32) -> Self {
        let dress = std::thread::scope(|s| {
            kinds()
                .map(|k| s.spawn(move || Dress { bodies: [k.grow(), k.grow_far(), k.standing(), k.standing_far()] }))
                .into_iter()
                .map(|h| h.join().expect("a bird"))
                .collect()
        });
        Self { all: Self::birds(w, t), dress }
    }

    fn birds(w: &Wave, t: f32) -> Vec<Bird> {
        let parts = [
            (0, Part::Line(0), 7),
            (1, Part::Wheel, 4),
            (2, Part::Fisher, 5),
            (3, Part::Wheel, 1),
            (0, Part::Sitter, 2),
            (1, Part::Sitter, 3),
            (4, Part::Sitter, 3),
        ];
        let mut all = Vec::new();
        for (kind, part, many) in parts {
            for k in 0..many {
                let own = luck(kind as f32 + 1.0, all.len() as f32 + 1.0);
                let part = if let Part::Line(_) = part { Part::Line(k) } else { part };
                let mut b = Bird { life: Life::new(kinds()[kind], Vec3::Y * 9.0, std::f32::consts::FRAC_PI_2, own), part, own, kind, next: 0.0, seen: Between::default() };
                b.enter(w, t, all.len() as f32, true);
                all.push(b);
            }
        }
        all
    }

    /// On by `dt`. `rider` is who they keep away from.
    pub fn step(&mut self, w: &Wave, rider: Vec3, t: f32, dt: f32, mut splash: impl FnMut(Splash)) {
        let curl = w.peel * t;
        for (k, b) in self.all.iter_mut().enumerate() {
            let at = b.life.at();
            let gone = match b.part {
                Part::Line(_) => at.x - curl > 95.0 || at.x - curl < -45.0,
                Part::Sitter => at.x - curl < -45.0,
                _ => (at.x - curl).abs() > 170.0,
            };
            if gone {
                b.enter(w, t, k as f32, false);
                b.keep(&self.dress);
                continue;
            }
            match b.part {
                Part::Line(n) => {
                    let ahead = crest(w, at.x + 14.0, t);
                    b.life.wish = Wish::Skim { to: Vec3::new(at.x + 28.0, 0.0, 2.0 * (ahead.z - 0.10 * n as f32) - at.z) };
                }
                Part::Wheel => {
                    let high = if b.kind == 3 { 21.0 } else { 7.0 + 5.0 * b.own };
                    let side = 9.0 + 12.0 * luck(b.own, 3.0);
                    b.life.wish = Wish::Circle { centre: Vec3::new(curl + 14.0 + 26.0 * luck(b.own, 5.0), high, side), round: 13.0 + 9.0 * b.own };
                }
                Part::Fisher => {
                    if b.life.doing == Doing::Flying && !matches!(b.life.wish, Wish::Fish { .. }) {
                        b.life.wish = Wish::Circle { centre: Vec3::new(curl + 20.0 + 9.0 * b.own, 7.5, 17.0), round: 9.0 + 6.0 * b.own };
                        if t > b.next && at.y > 5.0 {
                            b.next = t + 5.0 + 8.0 * luck(t, b.own);
                            b.life.wish = Wish::Fish { at: at + b.life.way.with_y(0.0) * 1.3 + Vec3::NEG_Y * (at.y + 0.6) };
                        }
                    }
                }
                Part::Sitter => {
                    // off before the surfer or the broken water gets there
                    let way = (at - rider).with_y(0.0);
                    if b.life.doing == Doing::Sitting && (way.length() < 7.0 + 7.0 * b.own || at.x - curl < 3.0 + 9.0 * b.own) {
                        b.life.wish = Wish::Circle { centre: at + way.normalize_or(Vec3::Z) * 22.0 + Vec3::Y * (6.0 + 3.0 * b.own), round: 18.0 };
                    }
                }
            }
            b.life.fly.wind = Wind { time: t, ..WIND };
            b.life.step(dt, |_| -100.0, |p| w.height(p.x, p.z, t));
            b.keep(&self.dress);
            for n in b.life.news() {
                if let News::Splash { at, speed } = n {
                    splash(Splash { at, vel: Vec3::new(0.0, 0.32 * speed, 0.0) });
                }
            }
        }
    }

    /// How many skins [`Self::skins`] gives.
    #[must_use]
    pub fn dresses(&self) -> usize {
        4 * self.dress.len()
    }

    /// Each kind of bird as it is at rest, four a kind, for `Look::add_animal` in this order.
    pub fn skins(&self) -> impl Iterator<Item = (Vec<Hung>, Vec<u32>)> {
        self.dress.iter().flat_map(|d| &d.bodies).map(|b| {
            let mut hung: Vec<Hung> = b
                .vertices
                .iter()
                .map(|v| Hung { skin: Corner { at: v.pos.to_array(), normal: v.normal.to_array(), colour: v.colour.to_array(), kind: if v.hair == 0.0 { HORN } else { DRY } }, bones: v.bones, weights: v.weights, grain: packed(v.grain) })
                .collect();
            let mut tris = b.indices.clone();
            see(b, &AIR_EYES, &mut hung, &mut tris);
            (hung, tris)
        })
    }

    /// Where the birds of a kind are, by its number: pelican, gull, tern, frigatebird, cormorant.
    pub fn of(&self, kind: usize) -> impl Iterator<Item = (Vec3, bool)> {
        self.all.iter().filter(move |b| b.kind == kind).map(|b| (b.life.at(), b.life.winged()))
    }

    /// Adds where their bones are now. `first` is the number of the first of [`Self::skins`].
    /// They are drawn `t` of the way from the step before the last to the last.
    pub fn show(&self, eye: Vec3, t: f32, first: usize, bones: &mut Vec<Bone>, herds: &mut Vec<Herd>) {
        let which = |b: &Bird| 4 * b.kind + b.seen.body() + usize::from(b.life.at().distance(eye) > FAR);
        for look in 0..4 * self.dress.len() {
            let from = bones.len();
            for b in self.all.iter().filter(|b| which(b) == look) {
                b.seen.show(t, bones);
            }
            let many = (bones.len() - from) / EACH;
            if many > 0 {
                herds.push(Herd { skin: first + look, many });
            }
        }
    }
}

impl Bird {
    /// Keeps the step it has just made, to be drawn. Near and far bodies have the same bones.
    fn keep(&mut self, dress: &[Dress]) {
        let body = if self.life.winged() { 0 } else { 2 };
        if let Some(d) = dress.get(self.kind) {
            self.seen.step(self.life.at(), body, |out| crate::pod::hang(&self.life.pose(), &d.bodies[body].rest, out));
        }
    }

    /// Comes into the bay: at the start anywhere, later from where nobody looks.
    fn enter(&mut self, w: &Wave, t: f32, k: f32, first: bool) {
        let curl = w.peel * t;
        let (a, b) = (luck(k, t), luck(t, k + 7.0));
        let kind = self.life.kind;
        let east = std::f32::consts::FRAC_PI_2;
        self.life = match self.part {
            Part::Line(n) => {
                let x = curl + if first { 12.0 } else { -18.0 } - 2.7 * n as f32;
                let top = crest(w, x, t);
                Life::new(kind, top + Vec3::new(0.0, 0.8, -0.10 * n as f32), east, self.own)
            }
            Part::Sitter => {
                let x = curl + if first { 20.0 + 90.0 * a } else { 110.0 + 50.0 * a };
                let z = 13.0 + 20.0 * b;
                let mut one = Life::sitting(kind, Vec3::new(x, w.height(x, z, t), z), a * std::f32::consts::TAU, self.own);
                // on water, not on its feet
                one.sit.float = 1.0;
                one
            }
            _ => {
                let x = curl + if first { 5.0 + 40.0 * a } else { 120.0 };
                Life::new(kind, Vec3::new(x, 8.0 + 5.0 * b, 8.0 + 14.0 * b), east, self.own)
            }
        };
        self.life.way = if self.part == Part::Sitter { Vec3::ZERO } else { Vec3::X * kind.manner.speed };
        self.next = t + 6.0 * a;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minute beside the wave: nobody flies through the water or jumps, the
    /// line stays over the crest, and the terns get wet.
    #[test]
    fn they_keep_over_the_water() {
        let w = Wave::default();
        let mut f = Flock { all: Flock::birds(&w, 10.0), dress: Vec::new() };
        let (dt, mut t, mut splashes, mut near) = (1.0 / 60.0, 10.0, 0, 0);
        let mut last: Vec<Vec3> = f.all.iter().map(|b| b.life.at()).collect();
        for _ in 0..3600 {
            t += dt;
            f.step(&w, Vec3::new(w.peel * t + 5.0, 1.0, 1.0), t, dt, |_| splashes += 1);
            for (b, l) in f.all.iter().zip(&mut last) {
                let p = b.life.at();
                assert!(p.is_finite());
                let gone = (p - *l).length();
                assert!(gone < 0.6 || gone > 20.0, "{:?} {:?} jumped {gone} m from {l} to {p}", b.part, b.life.doing);
                *l = p;
                if b.life.doing == Doing::Flying {
                    assert!(p.y > w.height(p.x, p.z, t) - 0.05, "{:?} is in the water", b.part);
                }
                if matches!(b.part, Part::Line(_)) && (p - crest(&w, p.x, t)).length() < 3.5 {
                    near += 1;
                }
            }
        }
        assert!(splashes >= 4, "{splashes} splashes");
        assert!(near > 7 * 3600 * 6 / 10, "the line kept to the crest {near} times");
    }

    /// No bone of a bird or of a dolphin beside the wave is thrown from one step to the next.
    #[test]
    fn nobody_jerks() {
        use crate::between::Jerks;
        let (w, dt) = (Wave::default(), 1.0 / 60.0);
        let mut f = Flock { all: Flock::birds(&w, 10.0), dress: Vec::new() };
        let mut pod = crate::pod::Pod::new(4, 2);
        let mut past = vec![Jerks::default(); f.all.len()];
        let mut wet = vec![Jerks::default(); 6];
        for n in 0..3000 {
            let t = 10.0 + n as f32 * dt;
            let was: Vec<bool> = f.all.iter().map(|b| b.life.winged()).collect();
            f.step(&w, Vec3::new(w.peel * t + 5.0, 1.0, 1.0), t, dt, |_| ());
            pod.step(&w, w.peel * t - 4.0, t, dt, |_| ());
            for ((b, past), was) in f.all.iter().zip(&mut past).zip(was) {
                if was != b.life.winged() {
                    *past = Jerks::default();
                }
                let push = past.step(&b.life.pose(), dt);
                // a tern that climbs from the water with its five beats a second does 335
                assert!(push < 380.0, "{:?} {:?} jerks with {push} m/s2 at {t}", b.part, b.life.doing);
            }
            for (k, (p, past)) in pod.poses().iter().zip(&mut wet).enumerate() {
                let push = past.step(p, dt);
                // those that leap are out of the water at once, and nothing holds their tails
                assert!(push < if k < 4 { 50.0 } else { 150.0 }, "dolphin {k} jerks with {push} m/s2 at {t}");
            }
        }
    }
}

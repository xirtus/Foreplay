// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A whole dive: the diver, everybody on the reef, the harpoon, the treasure,
//! and what all of them do to each other. Oxide keeps health, strength and
//! breath; Sisko flies the spear; Eris thinks for the sharks.

use super::blood::{Blood, Bodies};
use super::figure::Figure;
use super::finds::{self, CHEST, Finds, HINGE, News, THINGS};
use super::garden::{self, luck};
use super::harpoon::{Harpoon, Heard, Mark, Spear};
use super::life::{self, Animal, Life, Mover, Who, Zoo};
use super::shape::Shape;
use super::shark::{Act, Prey, Sharks};
use super::site::{Beam, Site};
use super::swim::{Diver, Event, Hands, STEP, TANK};
use super::wreck;
use crate::between::{Between, Pace};
use crate::look::{Beast, Bone, Eye, Look, Mote, Piece, Push, Under};
use crate::wave::ease;
use bevy_math::{Quat, Vec3};
use foreplay_fauna::{hammerhead::GREAT_HAMMERHEAD, reef_shark::GREY_REEF, shark::{self, GREAT_WHITE}};
use oxide_mst::MstRegistry;
use oxide_mst::vitals::{HitBone, PlayerVitals};
use sisko_core::ballistics::HitZone;

/// A shark's number for Sisko starts here; below it are the small animals.
const SHARK: u64 = 1 << 32;
/// Fauna's great white is 4.6 m long; those that come in over the reef are younger.
const SHARK_SIZE: f32 = 0.72;
const MOTES: usize = 1400;

/// What the hands do besides swimming.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Buttons {
    /// The gun is up.
    pub draw: bool,
    /// Once for each press.
    pub fire: bool,
    pub reel: bool,
    /// Dig, take, open.
    pub work: bool,
    pub lamp: bool,
    /// Fend off with both hands.
    pub push: bool,
}

/// Something to hear, and how loud.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cue {
    Bubbles(f32),
    Shot,
    Hit(f32),
    Clink(f32),
    Ping(f32),
    Dig,
    Find(u32),
    Bite,
    Nudge,
    Rush,
    Splash(f32),
    Home,
}

#[derive(Clone, Copy, Debug)]
struct Speck {
    at: Vec3,
    vel: Vec3,
    age: f32,
    lasts: f32,
    size: f32,
    grows: f32,
    kind: f32,
    strength: f32,
    luck: f32,
}

/// Where the picture is taken from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum From {
    #[default]
    Behind,
    Eyes,
}

#[allow(missing_debug_implementations)]
pub struct Dive {
    pub site: Site,
    pub diver: Diver,
    pub figure: Figure,
    pub zoo: Zoo,
    pub life: Life,
    pub sharks: Sharks,
    pub harpoon: Harpoon,
    pub finds: Finds,
    pub vitals: PlayerVitals,
    registry: MstRegistry,
    pub time: f32,
    /// How badly they bleed, 0 to 1.
    pub bleeds: f32,
    pub lamp: bool,
    /// The last thing to say, and when it was said.
    pub said: Option<(String, f32)>,
    pub cues: Vec<Cue>,
    pub caught: u32,
    pub from: From,
    /// Dark before the eyes: 0 awake, 1 gone.
    pub faint: f32,
    /// Red at the edge after a bite.
    pub sore: f32,
    aim: Vec3,
    specks: Vec<Speck>,
    bones: Vec<Bone>,
    beasts: Vec<Beast>,
    /// The last two steps of the animals, and of the sharks.
    seen: [Vec<Between>; 2],
    /// Seconds since the last step, which the picture is ahead of it.
    pub ahead: f32,
    pace: Pace,
    /// Where the diver was when the figure took their pose.
    posed: Vec3,
    motes: Vec<Mote>,
    blood: Blood,
    pieces: Vec<Piece>,
    first_find: usize,
    first_beast: usize,
    own_eyes: usize,
    own_hair: usize,
    count: u32,
    ping: f32,
    drip: f32,
    fend: f32,
    seat: Option<Vec3>,
    glare: f32,
    shake: f32,
    ship: usize,
    start: Vec3,
}

impl Dive {
    /// `name` is somebody of Persona's cast, `strands` how many hairs, `many` how full the sea is (1 is full).
    #[must_use]
    pub fn new(name: &str, strands: usize, many: f32, start: Vec3) -> Option<Self> {
        let mut site = Site::reef()?;
        let (m, q) = (wreck::middle(&site), wreck::turn());
        let beams = wreck::ship().1.iter().map(|b| Beam { a: m + q * b.a, b: m + q * b.b, r: b.r }).collect();
        site.set_beams(beams);
        garden::set_stones(&mut site);
        let life = Life::new(&site, many);
        let mut sharks = Vec::new();
        let mut pack = |who, plan: &'static shark::Shark, size: f32, places: &[[f32; 3]]| {
            for p in &places[..(places.len() as f32 * many).ceil().min(places.len() as f32) as usize] {
                let k = sharks.len();
                let p = site.over(Vec3::from(*p), 1.5);
                sharks.push(Animal::new(who, Mover::Hunter(Box::new(plan.swimmer(p, k as f32, k as f32 * 1.7))), size * (0.85 + 0.30 * luck(k, 501)), 1500 + k));
            }
        };
        pack(Who::Shark, &GREAT_WHITE, SHARK_SIZE, &[[38.0, -8.0, -44.0], [-70.0, -9.0, -8.0], [12.0, -14.0, -72.0]]);
        // grey reef sharks go about together at the edge of the wall, great hammerheads alone over the sand of the rays
        pack(Who::ReefShark, &GREY_REEF, 1.0, &[[2.0, -9.0, -50.0], [8.0, -10.0, -54.0], [14.0, -8.0, -49.0], [-5.0, -9.0, -53.0], [20.0, -10.0, -55.0]]);
        pack(Who::Hammerhead, &GREAT_HAMMERHEAD, 1.0, &[[16.0, -99.0, -6.0], [-34.0, -99.0, 30.0]]);
        let finds = Finds::new(&site, 1);
        let diver = Diver::new(start, 2.8);
        Some(Self {
            figure: Figure::new(name, strands)?,
            zoo: Zoo::new(),
            life,
            sharks: Sharks::new(sharks),
            harpoon: Harpoon::default(),
            finds,
            vitals: PlayerVitals { ambient_temp_c: 24.0, oxygen_submerged_drain_per_s: 2.2, ..Default::default() },
            registry: MstRegistry::builtin().ok()?,
            time: 10.0,
            bleeds: 0.0,
            lamp: false,
            said: None,
            cues: Vec::new(),
            caught: 0,
            from: From::Behind,
            faint: 0.0,
            sore: 0.0,
            aim: Vec3::Z,
            specks: Vec::new(),
            bones: Vec::new(),
            beasts: Vec::new(),
            seen: [Vec::new(), Vec::new()],
            ahead: 0.0,
            pace: Pace::default(),
            posed: start,
            motes: Vec::new(),
            blood: Blood::default(),
            pieces: Vec::new(),
            first_find: 0,
            first_beast: 0,
            own_eyes: 0,
            own_hair: 0,
            count: 0,
            ping: 0.0,
            drip: 0.0,
            fend: 0.0,
            seat: None,
            glare: 1.0,
            shake: 0.0,
            ship: 0,
            start,
            site,
            diver,
        })
    }

    /// Hands everything that is drawn to the picture, once.
    pub fn dress(&mut self, look: &mut Look) {
        look.open_reef(&self.site, &self.figure.sight.eye);
        garden::plant(look, &self.site);
        let far = 1e9;
        let ship = wreck::ship().0;
        self.ship = look.add_piece(&[(&ship.corners, &ship.tris, far)]);
        for (k, s) in finds::shapes().iter().enumerate() {
            let id = look.add_piece(&[(&s.corners, &s.tris, if k == CHEST || k == THINGS.len() { 60.0 } else { 22.0 })]);
            if k == 0 {
                self.first_find = id;
            }
        }
        for (k, kind) in self.zoo.kinds.iter().enumerate() {
            let lods: Vec<_> = kind.lods.iter().map(|(c, i, f)| (&c[..], &i[..], *f)).collect();
            let id = look.add_beast(&lods);
            if k == 0 {
                self.first_beast = id;
            }
        }
        let (c, i) = self.figure.eyeballs();
        self.own_eyes = look.add_beast(&[(&c, &i, 60.0)]);
        let hair = self.figure.hair();
        self.own_hair = look.add_beast(&hair.iter().map(|(c, i, far)| (&c[..], &i[..], *far)).collect::<Vec<_>>());
    }

    fn say(&mut self, words: impl Into<String>) {
        self.said = Some((words.into(), self.time));
    }

    fn speck(&mut self, s: Speck) {
        if self.specks.len() >= MOTES {
            self.specks.swap_remove(self.count as usize % MOTES);
        }
        self.specks.push(s);
    }

    fn bubbles(&mut self, at: Vec3, with: Vec3, n: usize, big: f32) {
        for k in 0..n {
            let id = self.count as usize * 13 + k;
            let r = 0.0025 + big * 0.013 * luck(id, 510).powi(3);
            let out = Vec3::new(luck(id, 511) - 0.5, luck(id, 512) * 0.6, luck(id, 513) - 0.5);
            self.speck(Speck { at: at + out * 0.06, vel: with * 0.5 + out * 0.8, age: 0.0, lasts: 30.0, size: r, grows: 0.0, kind: 0.0, strength: 1.0, luck: luck(id, 514) });
        }
    }

    /// Air dragged under: clouds of bubbles too fine to tell apart, which rise and thin out.
    fn plume(&mut self, at: Vec3, vel: Vec3, n: usize) {
        for k in 0..n {
            let l = |n| luck(self.count as usize * 41 + k, n);
            let out = Vec3::new(l(560) - 0.5, l(561) - 0.5, l(562) - 0.5);
            let down = if vel.y < 0.0 { vel } else { vel.with_y(-0.5) * 0.3 };
            self.speck(Speck { at: at + down * 0.30 * l(563) + out * 0.5 - Vec3::Y * 0.25, vel: down * 0.45 * l(563) + out * 0.9, age: 0.0, lasts: 1.6 + 1.8 * l(564), size: 0.10 + 0.20 * l(565), grows: 0.34, kind: 4.0, strength: 0.20, luck: l(566) });
        }
    }

    /// White water thrown up at `at`, on along `way`.
    fn spray(&mut self, at: Vec3, way: Vec3, n: usize, much: f32) {
        for k in 0..n {
            // a crown of drops: the fine ones fly far, the thick ones stay low
            let l = |n| luck(self.count as usize * 131 + k, n);
            let round = l(530) * std::f32::consts::TAU;
            let out = Vec3::new(round.cos(), 0.0, round.sin());
            let thick = k % 4 == 0;
            let up = if thick { 0.8 + 2.2 * l(534) } else { 1.0 + 3.8 * l(534).powf(1.4) };
            let vel = out * (0.3 + 1.5 * l(532)) + way * (0.12 + 0.40 * l(533)) + Vec3::Y * up * (0.45 + 0.55 * much);
            let size = if thick { 0.12 + 0.16 * l(535) } else { 0.008 + 0.022 * l(531).powi(2) };
            self.speck(Speck { at: at + out * 0.35 * l(536), vel, age: 0.0, lasts: 2.0, size, grows: if thick { 0.45 } else { 0.0 }, kind: 2.0, strength: if thick { 0.26 } else { 0.9 }, luck: l(537) });
        }
    }

    /// A dolphin goes out of the water or comes in: spray and foam above, a plume of bubbles below.
    fn splash(&mut self, s: life::Splash) {
        let far = s.at.distance(self.diver.at);
        self.cues.push(Cue::Splash((s.vel.length() * 0.14).min(1.0) / (1.0 + far * far / 90.0)));
        if far > 45.0 {
            return;
        }
        let (falls, way) = (s.vel.y < 0.0, s.vel.with_y(0.0));
        let much = if falls { 1.0 } else { 0.45 };
        self.spray(s.at, way, (100.0 * much) as usize, much);
        for k in 0..(12.0 * much) as usize {
            let l = |n| luck(self.count as usize * 31 + k, n);
            let off = Vec3::new(l(540) - 0.5, 0.0, l(541) - 0.5) * 1.4 + way * 0.16 * l(542);
            self.speck(Speck { at: s.at + off, vel: Vec3::ZERO, age: 0.0, lasts: 4.0 + 4.0 * l(543), size: 0.30 + 0.35 * l(544), grows: 0.28, kind: 3.0, strength: 0.5 + 0.35 * much, luck: l(545) });
        }
        // the air it takes down with it
        self.plume(s.at, s.vel, (12.0 * much * much) as usize);
        for k in 0..(110.0 * much) as usize {
            let l = |n| luck(self.count as usize * 37 + k, n);
            let (deep, out) = (l(550), Vec3::new(l(551) - 0.5, l(552) - 0.5, l(553) - 0.5));
            let down = if falls { s.vel } else { way * 0.5 - Vec3::Y };
            let at = s.at + down * 0.22 * deep + out * (0.7 - 0.3 * deep) - Vec3::Y * 0.12;
            self.speck(Speck { at, vel: down * (0.2 + 0.5 * deep) + out, age: 0.0, lasts: 30.0, size: 0.003 + 0.016 * l(554).powi(3), grows: 0.0, kind: 0.0, strength: 1.0, luck: l(555) });
        }
    }

    fn cloud(&mut self, at: Vec3, with: Vec3, kind: f32, size: f32, strength: f32, lasts: f32) {
        let l = luck(self.count as usize + self.specks.len() * 7, 515);
        self.speck(Speck { at, vel: with, age: 0.0, lasts, size, grows: size * 1.4, kind, strength, luck: l });
    }

    fn hurt(&mut self, much: f32, bone: HitBone, bleeds: f32) {
        self.vitals.apply_damage(much, bone);
        self.bleeds = (self.bleeds + bleeds).min(1.0);
        self.sore = 1.0;
        self.shake = 1.0;
    }

    fn marks(&self) -> Vec<Mark> {
        let mut out = Vec::new();
        let me = self.diver.at;
        for (k, a) in self.life.all.iter().enumerate() {
            if a.who.is_fish() && a.at().distance(me) < 24.0 {
                out.push(Mark { id: k as u64, at: a.at(), radius: match a.who { Who::Salmon | Who::Jack | Who::Grouper => 0.17, Who::Sardine | Who::Wrasse => 0.08, _ => 0.13 } * a.size, zone: HitZone::Torso, health: a.health.max(1.0) });
            }
        }
        for (k, s) in self.sharks.all.iter().enumerate() {
            for (along, r, zone) in [(0.08, 0.042, HitZone::Head), (0.24, 0.076, HitZone::Torso), (0.42, 0.080, HitZone::Torso), (0.62, 0.050, HitZone::Limb), (0.82, 0.026, HitZone::Limb)] {
                out.push(Mark { id: SHARK + k as u64, at: s.body.spot(&self.zoo, along), radius: r * self.zoo.kind(s.body.who).long * s.body.size, zone, health: s.body.health.max(1.0) });
            }
        }
        out
    }

    /// Somebody one should not shoot at is in the way of the spear.
    #[must_use]
    pub fn sheltered(&self) -> bool {
        let (o, a) = (self.muzzle(), self.aim);
        self.life.all.iter().chain(self.sharks.all.iter().map(|s| &s.body)).filter(|b| b.who.sheltered()).any(|b| {
            let d = b.at() - o;
            let t = d.dot(a);
            t > 0.0 && t < 14.0 && (d - a * t).length() < self.zoo.kind(b.who).long * b.size * 0.45
        })
    }

    #[must_use]
    pub fn muzzle(&self) -> Vec3 {
        let (at, turn) = self.figure.gun_at(self.aim);
        at + turn * Vec3::new(0.0, 0.024, 0.80)
    }

    /// One step of [`STEP`] seconds.
    pub fn step(&mut self, hands: &Hands, b: &Buttons) {
        let dt = STEP;
        self.time += dt;
        self.count += 1;
        let t = self.time;
        self.aim = self.aim.lerp(hands.aim.normalize_or(Vec3::Z), 1.0 - (-dt * 18.0).exp()).normalize_or(Vec3::Z);
        self.fend = (self.fend - dt).max(0.0);
        self.shake *= (-dt * 5.0).exp();
        self.sore *= (-dt * 0.8).exp();
        if self.vitals.dead {
            self.faint += dt * 0.5;
            if self.faint > 1.6 {
                self.wake_up();
            }
        } else {
            let low = 1.0 - self.vitals.oxygen / self.vitals.max_oxygen;
            self.faint += (ease(0.62, 1.0, low) * 0.85 - self.faint) * (1.0 - (-dt * 2.0).exp());
        }

        // ---- the diver
        let strength = self.vitals.stamina / self.vitals.max_stamina;
        let hands = if self.vitals.dead { Hands { go: Default::default(), rise: 0.0, sprint: false, ..*hands } } else { Hands { steady: b.draw, ..*hands } };
        let mut heard = Vec::new();
        self.diver.step(&self.site, t, &hands, strength, |e| heard.push(e));
        self.pace.step(self.diver.at, dt);
        for e in heard {
            match e {
                Event::Bubbles(much) => {
                    let (at, v) = (self.figure.bubbles(), self.diver.vel);
                    self.bubbles(at, v, 4 + (much * 7.0) as usize, 1.0);
                    self.life.puff(at);
                    self.cues.push(Cue::Bubbles(much));
                }
                Event::Surface(v) => {
                    self.cues.push(Cue::Splash((v.abs() * 0.4).min(1.0)));
                    if v < 0.0 {
                        let at = self.diver.at;
                        self.bubbles(at, Vec3::NEG_Y * 1.5, 50, 1.3);
                    }
                }
                Event::Silt(at, much) => self.cloud(at, Vec3::Y * 0.10, 1.0, 0.18, 0.30 * much.min(1.5), 7.0),
                Event::Knock(at, hard) => {
                    self.cloud(at, Vec3::ZERO, 1.0, 0.15, 0.3, 4.0);
                    self.cues.push(Cue::Clink(0.3));
                    if hard > 2.2 {
                        self.hurt((hard - 2.0) * 4.0, HitBone::UpperArm, 0.0);
                    }
                }
                Event::LastBreath => self.say("The tank is empty. Swim up!"),
            }
        }
        let v = &mut self.vitals;
        v.submerged = !self.diver.breathes();
        v.sprinting = hands.sprint && self.diver.effort > 1.1;
        v.resting = self.diver.effort < 0.15;
        v.tick(dt, &self.registry);
        // a wound closes by itself in a minute
        self.bleeds = (self.bleeds - dt / 60.0).max(0.0);
        if self.bleeds > 0.02 && !self.vitals.dead {
            self.vitals.apply_damage(self.bleeds * 1.1 * dt, HitBone::Torso);
            self.drip -= dt;
            if self.drip < 0.0 {
                self.drip = 0.16 + 0.3 * (1.0 - self.bleeds);
                let at = self.diver.at + self.diver.turn * Vec3::new(0.1, 0.0, -0.5);
                self.sharks.bleed(at, 0.10 * self.bleeds);
            }
        }

        if self.count.is_multiple_of(2) {
            let h = 2.0 * dt;
            self.figure.loaded = self.harpoon.ready();
            self.figure.follow(&self.diver, self.aim, b.draw && !self.vitals.dead, h);
            self.posed = self.diver.at;
            self.sea_life(h);
            self.keep();
            self.small_things(h);
        }
        self.gun(b);

        // ---- treasure
        let hand = self.diver.at + self.diver.ahead() * 0.6;
        let (mut news, near) = (Vec::new(), hand - Vec3::Y * 0.2);
        if !b.draw {
            self.finds.step(&mut self.site, near, b.work && !self.vitals.dead, dt, |n| news.push(n));
        }
        for n in news {
            match n {
                News::Digs(at) => {
                    let id = self.count as usize;
                    let out = Vec3::new(luck(id, 520) - 0.5, 0.45, luck(id, 521) - 0.5);
                    self.cloud(at + out * 0.2, out * 0.5, 1.0, 0.16, 0.42, 6.0);
                    self.cues.push(Cue::Dig);
                }
                News::Bare(what) => self.say(THINGS[what].name),
                News::Taken(what) => {
                    self.say(format!("{}   +{}", THINGS[what].name, THINGS[what].worth));
                    self.cues.push(Cue::Find(THINGS[what].worth));
                }
                News::Chart(_) => self.say("The chart is whole. Follow the mark to the captain's chest"),
                News::Opens(at) => {
                    for k in 0..8 {
                        let a = k as f32 * 0.8;
                        self.cloud(at + Vec3::new(a.cos(), 0.3, a.sin()) * 0.4, Vec3::new(a.cos(), 0.3, a.sin()) * 0.3, 1.0, 0.25, 0.35, 6.0);
                    }
                    self.bubbles(at, Vec3::Y, 60, 1.5);
                }
            }
        }
        if let Some((far, _)) = self.finds.metal(self.diver.at) {
            self.ping -= dt;
            if self.ping < 0.0 {
                self.ping = 0.09 + 0.10 * far.powf(1.15);
                self.cues.push(Cue::Ping(1.0 - far / 11.0));
            }
        }
        if b.push && self.fend <= 0.0 && !self.vitals.dead {
            self.fend = 0.8;
            let at = self.diver.at;
            let near = (0..self.sharks.all.len()).find(|k| self.sharks.all[*k].body.spot(&self.zoo, 0.1).distance(at) < 1.9);
            if let Some(k) = near {
                self.vitals.spend_stamina(12.0f32.min(self.vitals.stamina));
                let away = (self.sharks.all[k].body.at() - at).normalize_or(Vec3::X);
                self.sharks.all[k].tow += away * 4.0;
                self.sharks.sting(k, 0.55, f64::from(t));
                self.diver.shove(-away * 1.2, Vec3::ZERO);
                self.cues.push(Cue::Hit(0.5));
                self.say("Fended off");
            }
        }
    }

    /// Keeps the step the animals have just made, to be drawn.
    fn keep(&mut self) {
        let zoo = &self.zoo;
        let [fish, sharks] = &mut self.seen;
        fish.resize(self.life.all.len(), Between::default());
        sharks.resize(self.sharks.all.len(), Between::default());
        for (a, s) in self.life.all.iter().zip(fish).chain(self.sharks.all.iter().map(|s| &s.body).zip(sharks)) {
            a.keep(zoo, s);
        }
    }

    /// Seconds since animals, figure and small things made their last step: they make one of two.
    fn late(&self) -> f32 {
        self.ahead + if self.count.is_multiple_of(2) { 0.0 } else { STEP }
    }

    /// How far the diver has got since the figure took their pose.
    fn gone(&self) -> Vec3 {
        let off = self.diver.at - self.posed;
        // one who was put somewhere else is not drawn on the way there
        if off.length() < 0.5 { off + self.pace.vel * self.ahead } else { Vec3::ZERO }
    }

    fn wake_up(&mut self) {
        let start = self.start;
        self.diver = Diver::new(start, 2.8);
        self.vitals = PlayerVitals { ambient_temp_c: 24.0, oxygen_submerged_drain_per_s: 2.2, ..Default::default() };
        self.bleeds = 0.0;
        self.faint = 0.9;
        self.harpoon = Harpoon::default();
        self.sharks.scents.clear();
        self.blood.clear();
        self.seat = None;
        self.say("A dolphin brought you up. Your finds are safe");
    }

    fn gun(&mut self, b: &Buttons) {
        let (dt, t) = (STEP, self.time);
        let muzzle = self.muzzle();
        if b.fire && b.draw && self.figure.armed > 0.7 && !self.vitals.dead {
            if self.harpoon.ready() && self.sheltered() {
                self.say("Not at them");
            } else if self.harpoon.fire(muzzle, self.aim, self.diver.vel) {
                self.figure.fire();
                self.diver.shove(-self.aim * 0.35, Vec3::ZERO);
                self.shake = 0.5;
                self.cues.push(Cue::Shot);
                self.life.alarm(muzzle, 9.0);
                self.bubbles(muzzle, self.aim * 5.0, 26, 0.7);
            }
        }
        let marks = if matches!(self.harpoon.spear, Spear::Flies(_)) { self.marks() } else { Vec::new() };
        let mut heard = Vec::new();
        let (life, sharks) = (&self.life, &self.sharks);
        let body = |id: u64| if id >= SHARK { sharks.all.get((id - SHARK) as usize).map(|s| (s.body.at(), s.body.mover.way().0)) } else { life.all.get(id as usize).map(|a| (a.at(), a.mover.way().0)) };
        let (pull, drags) = self.harpoon.step(&self.site, t, dt, muzzle, b.reel, &marks, body, |h| heard.push(h));
        self.diver.vel += pull * dt;
        if let Some((id, v)) = drags {
            if id >= SHARK {
                let s = &mut self.sharks.all[(id - SHARK) as usize];
                s.tow += v * 0.5 * dt;
                if s.body.health > 0.0 {
                    // it drags the diver through the water as long as the barbs hold
                    self.diver.vel += -v * 0.9 * dt;
                }
            } else {
                let a = &mut self.life.all[id as usize];
                a.mover.put(a.at() + v * dt);
            }
        }
        if matches!(self.harpoon.spear, Spear::Flies(_)) && self.count.is_multiple_of(3) {
            let at = self.harpoon.at;
            self.bubbles(at, Vec3::ZERO, 2, 0.4);
        }
        for h in heard {
            match h {
                Heard::Hit { id, at, way, damage, killed, head } => {
                    self.cues.push(Cue::Hit(1.0));
                    let small = if id >= SHARK { (id - SHARK) as usize } else { id as usize };
                    let who = if id >= SHARK { &self.sharks.all[small].body } else { &self.life.all[small] };
                    self.blood.pierced(&self.zoo, who, id >= SHARK, small, at, way);
                    self.sharks.bleed(at, if id >= SHARK { 0.9 } else { 0.45 });
                    if id >= SHARK {
                        let k = (id - SHARK) as usize;
                        let s = &mut self.sharks.all[k].body;
                        s.health = (s.health - damage * 0.55).max(0.0);
                        let dead = s.health <= 0.0;
                        self.sharks.sting(k, 0.7, f64::from(t));
                        self.say(if dead { "Shark killed" } else if head { "In the head" } else { "Shark hit" });
                    } else {
                        let a = &mut self.life.all[id as usize];
                        a.health = (a.health - damage).max(0.0);
                        if killed {
                            self.say("Fish speared. Reel it in before the sharks smell it");
                        }
                    }
                }
                Heard::Rock(at) => {
                    self.cues.push(Cue::Clink(1.0));
                    self.cloud(at, Vec3::ZERO, 1.0, 0.10, 0.5, 4.0);
                }
                Heard::Glances(_) => self.cues.push(Cue::Clink(0.7)),
                Heard::Home(who) => {
                    self.cues.push(Cue::Home);
                    if let Some(id) = who.filter(|id| *id < SHARK) {
                        self.caught += 1;
                        self.say(format!("Fish caught: {}", self.caught));
                        self.blood.healed(id as usize);
                        self.life.renew(id as usize);
                    }
                }
                Heard::Free(_) => self.say("The spear came loose"),
            }
        }
    }

    fn sea_life(&mut self, dt: f32) {
        let t = self.time;
        let me = self.diver.at;
        let danger = self.sharks.danger();
        self.life.step(&self.site, t, dt, &life::News { diver: me, vel: self.diver.vel, aim: self.aim, danger });
        if self.vitals.health < 45.0 && danger.is_some() {
            // friends come when it gets bad
            self.life.call_dolphins(danger.unwrap_or(me));
        }
        for s in std::mem::take(&mut self.life.splashes) {
            self.splash(s);
        }
        // the water it drags up and pushes aside while its body goes through
        let through: Vec<(Vec3, Vec3)> = self.life.all.iter().filter(|a| a.leaps()).filter_map(|a| {
            let (p, (way, fast)) = (a.at(), a.mover.way());
            let sea = self.site.sea(p.x, p.z, t);
            let along = (sea - p.y) / way.y;
            (along.abs() < 1.1 * a.size && p.distance(me) < 45.0).then(|| (p + way * along, way.with_y(0.0) * fast))
        }).collect();
        for (at, way) in through {
            self.spray(at, way, 3, 0.25);
        }
        // it comes in with a coat of air, and sheds it on the way down
        let coated: Vec<(Vec3, Vec3)> = self.life.all.iter().filter(|a| a.sheds()).map(|a| { let (way, fast) = a.mover.way(); (a.at() - way * a.size * (1.6 * luck(self.count as usize, 567) - 0.4), way * fast) }).collect();
        for (at, vel) in coated {
            if self.count % 3 == 0 {
                self.plume(at, vel * 0.3, 1);
            }
            self.bubbles(at, vel * 0.3, 2, 0.8);
        }
        let near = |a: &&Animal| a.at().distance(me) < 60.0;
        let food: Vec<(usize, Vec3)> = self.life.all.iter().enumerate().filter(|(_, a)| a.who.is_fish() && a.health < 12.0).map(|(k, a)| (k, a.at())).collect();
        let dolphins: Vec<Vec3> = self.life.all.iter().filter(near).filter(|a| a.who == Who::Dolphin).map(Animal::at).collect();
        let (eye, _) = self.figure.eyes();
        let prey = Prey { at: me, vel: self.diver.vel, eye, aim: self.aim, bleeds: self.bleeds, alive: !self.vitals.dead && self.diver.depth > 0.0 };
        let zoo = &self.zoo;
        let mut acts = Vec::new();
        self.sharks.step(&self.site, t, dt, &prey, &food, &dolphins, |who| zoo.kind(who).long, |a| acts.push(a));
        for a in acts {
            match a {
                Act::Rushes(_) => self.cues.push(Cue::Rush),
                Act::Bites(k, at) => {
                    let way = self.sharks.all[k].body.mover.way().0;
                    // the smaller the mouth, the smaller the wound
                    let much = if self.sharks.all[k].body.who == Who::ReefShark { 0.45 } else { 1.0 };
                    self.bitten(at, way, much);
                }
                Act::Nudges(k, _) => {
                    let way = self.sharks.all[k].body.mover.way().0;
                    self.vitals.apply_damage(4.0, HitBone::Torso);
                    self.diver.shove(way * 1.6, Vec3::Y * 1.0);
                    self.shake = 0.6;
                    self.cues.push(Cue::Nudge);
                }
                Act::Eats(_, id) => {
                    let at = self.life.all[id].at();
                    self.blood.healed(id);
                    self.blood.eaten(at);
                    if matches!(self.harpoon.spear, Spear::In(i, ..) if i == id as u64) {
                        self.harpoon.cut();
                        self.say("A shark took your fish");
                    }
                    self.life.renew(id);
                }
            }
        }
    }

    /// Teeth close on the diver at `at`, and whoever has them goes on along `way`.
    pub fn bitten(&mut self, at: Vec3, way: Vec3, much: f32) {
        self.hurt(24.0 * much, HitBone::Torso, 0.45 * much);
        self.diver.shove(way * 3.2, Vec3::Y.cross(way) * 2.5);
        self.sharks.bleed(at, 0.8 * much);
        self.blood.bitten(self.figure.ends()[0], self.diver.turn, at);
        self.bubbles(at, way, 40, 1.0);
        self.cues.push(Cue::Bite);
    }

    fn small_things(&mut self, dt: f32) {
        let t = self.time;
        let site = &self.site;
        for s in &mut self.specks {
            s.age += dt;
            let flow = site.water(s.at, t);
            if s.kind == 0.0 {
                // small ones go straight up, larger ones reel from side to side; all grow on the way
                let up = 0.16 + 0.28 * ease(0.002, 0.010, s.size);
                let reel = Vec3::new((t * 11.0 + s.luck * 40.0).sin(), 0.0, (t * 9.0 + s.luck * 70.0).cos()) * 0.12 * ease(0.003, 0.009, s.size);
                s.vel += (flow + Vec3::Y * up + reel - s.vel) * (1.0 - (-dt * 7.0).exp());
                s.size *= 1.0 + 0.33 * up * dt / (10.0 - s.at.y).max(10.0);
                if s.at.y > site.sea(s.at.x, s.at.z, t) - 0.02 {
                    s.lasts = 0.0;
                }
            } else if s.kind == 2.0 {
                // drops fall, mist is held up by the air
                s.vel.y -= 9.81 * dt;
                s.vel *= (-dt * if s.grows > 0.0 { 2.2 } else { 0.4 }).exp();
                s.size += s.grows * dt;
                if s.vel.y < 0.0 && s.at.y < site.sea(s.at.x, s.at.z, t) {
                    s.lasts = 0.0;
                }
            } else if s.kind == 4.0 {
                s.vel += (flow + Vec3::Y * 0.32 - s.vel) * (1.0 - (-dt * 3.0).exp());
                s.size += s.grows * dt * (-s.age * 0.8).exp();
                if s.at.y + 0.5 * s.size > site.sea(s.at.x, s.at.z, t) {
                    s.vel.y = s.vel.y.min(0.0);
                }
            } else if s.kind == 3.0 {
                // foam rides on the sea
                s.vel = flow.with_y(0.0);
                s.size += s.grows * dt * (-s.age * 0.6).exp();
                s.at.y = site.sea(s.at.x, s.at.z, t) + 0.04;
            } else {
                s.vel += (flow - s.vel) * (1.0 - (-dt * 1.6).exp());
                s.size += s.grows * dt * (-s.age * 0.55).exp();
            }
            s.at += s.vel * dt;
        }
        self.specks.retain(|s| s.age < s.lasts);
    }

    /// Where the picture is taken from now; called once a picture.
    pub fn camera(&mut self, draws: bool, dt: f32) -> Eye {
        let (gone, time) = (self.gone(), self.time + self.ahead);
        let here = self.diver.at + self.pace.vel * self.ahead;
        let (d, aim) = (&self.diver, self.aim);
        let sea = self.site.sea(here.x, here.z, time);
        let right = aim.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(aim);
        let k = self.figure.armed;
        let shake = Vec3::new((self.time * 71.0).sin(), (self.time * 83.0).cos(), 0.0) * self.shake * 0.035;
        if self.from == From::Eyes {
            let (eye, _) = self.figure.eyes();
            let at = eye + gone + aim * 0.07 + shake * 0.5;
            return Eye { at, to: at + aim, up: Vec3::Y, fov: 78.0 - 14.0 * k, wet: 0.0, under: at.y < sea };
        }
        let fast = ease(1.5, 3.5, d.vel.length());
        // with the gun up it looks over the shoulder, not over the hips
        let mid = here + d.ahead() * 0.42 * k;
        let back = (3.3 + 0.7 * fast) * (1.0 - k) + 1.35 * k;
        let side = 0.35 * (1.0 - k) + 0.62 * k;
        let want = mid + right * side + up * (0.62 * (1.0 - k) + 0.40 * k) - aim * back;
        // never inside a rock: from the diver outwards as far as there is water
        let from = mid + up * 0.35;
        let way = want - from;
        let far = way.length();
        let free = self.site.hit(from, way / far.max(1e-3), far + 0.25).map_or(far, |h| (h - 0.25).max(0.35));
        let mut goal = from + way / far.max(1e-3) * free.min(far);
        // one side of the surface or the other, never across it
        let top = self.site.sea(goal.x, goal.z, time);
        let on_top = d.depth < 0.45 && aim.y > -0.45;
        goal.y = if on_top { goal.y.max(top + 0.32) } else { goal.y.min(top - 0.28) };
        let s = self.seat.get_or_insert(goal - here);
        let soft = 1.0 - (-dt * if draws { 14.0 } else { 8.0 }).exp();
        *s = s.lerp(goal - here, soft);
        // it lags behind, but never on the far side of a rock
        let far = (here + *s - from).length();
        let way = (here + *s - from) / far.max(1e-3);
        if let Some(h) = self.site.hit(from, way, far + 0.2) {
            *s = from + way * (h - 0.2).max(0.3) - here;
        }
        let mut at = here + *s;
        let top = self.site.sea(at.x, at.z, time);
        let under = at.y < top;
        if (at.y - top).abs() < 0.12 {
            at.y = if under { top - 0.12 } else { top + 0.12 };
        }
        let (room, out) = self.site.room(at);
        if room < 0.18 {
            at += out * (0.18 - room);
        }
        let to = mid + up * 0.30 + right * side + aim * 6.0;
        Eye { at: at + shake, to, up: Vec3::Y, fov: 68.0 - 16.0 * k + 8.0 * fast, wet: 0.0, under }
    }

    /// The middle of the newest cloud of blood.
    #[must_use]
    pub fn stain(&self) -> Option<Vec3> {
        self.blood.newest()
    }

    /// `much` m³ of oil on the surface over `at`.
    pub fn spill(&mut self, at: Vec3, much: f32) {
        self.blood.spill(at, much);
    }

    /// Where most of the oil on the surface is.
    #[must_use]
    pub fn film(&self) -> Option<Vec3> {
        self.blood.film().into_iter().filter(|p| p[3] > 0.0).max_by(|a, b| (a[3] / (a[2] * a[2])).total_cmp(&(b[3] / (b[2] * b[2])))).map(|p| Vec3::new(p[0], 0.0, p[1]))
    }

    /// Moves the blood in the water on by `dt` seconds; once a picture, before [`Dive::draw`].
    pub fn mix(&mut self, look: &mut Look, dt: f32) {
        if self.blood.is_empty() {
            look.mix(&[], dt);
            return;
        }
        let b = Bodies { zoo: &self.zoo, fish: &self.life.all, sharks: &self.sharks.all, diver: self.figure.ends(), lies: self.diver.turn };
        look.mix(self.blood.flows(&self.site, self.time, dt, &b), dt);
    }

    /// Everything as it is now, drawn into `out`.
    pub fn draw(&mut self, look: &mut Look, out: &wgpu::TextureView, size: (u32, u32), eye: Eye, dt: f32) {
        self.bones.clear();
        self.beasts.clear();
        if self.seen[0].len() != self.life.all.len() {
            self.keep();
        }
        let (late, gone) = (self.late(), self.gone());
        let t = late / (2.0 * STEP);
        for (a, s) in self.life.all.iter().zip(&self.seen[0]).chain(self.sharks.all.iter().map(|s| &s.body).zip(&self.seen[1])) {
            a.show(s, t, &mut self.beasts, &mut self.bones);
        }
        for b in &mut self.beasts {
            b.model += self.first_beast;
        }
        // the diver, the spear and its line
        let own = self.from != From::Eyes;
        let (mut corners, index) = self.figure.draw(self.aim);
        let mut all = Shape { corners: std::mem::take(&mut corners), tris: index.to_vec() };
        for c in &mut all.corners {
            c.at = (Vec3::from(c.at) + gone).to_array();
        }
        // a spear that sticks in a fish goes with it
        let fish = if let Spear::In(id, ..) = self.harpoon.spear { id } else { u64::MAX };
        let with = if fish >= SHARK { self.seen[1].get((fish - SHARK) as usize) } else { self.seen[0].get(fish as usize) };
        self.harpoon.draw(&mut all, &self.figure.spear, with.map_or(Vec3::ZERO, |s| s.at(t) - s.at(1.0)));
        if !own {
            // the eyes look out of the head: nothing of it is drawn
            let head = self.figure.eyes().0 + gone;
            let near = |i: &u32| Vec3::from(all.corners[*i as usize].at).distance_squared(head) < 0.052;
            all.tris = all.tris.chunks_exact(3).filter(|t| !t.iter().any(near)).flatten().copied().collect();
        }
        look.set_rider(&all.corners, &all.tris, &self.figure.places);
        if own {
            // they look at what matters most: a shark that comes, or where they are going
            let to = self.sharks.danger().unwrap_or(self.diver.at + self.aim * 8.0);
            let first = self.bones.len() as u32;
            self.bones.extend(self.figure.looks_at(to - gone, self.time).map(|[turn, add]| [turn, [add[0] + gone.x, add[1] + gone.y, add[2] + gone.z, add[3]]]));
            let at = self.figure.eyes().0 + gone;
            self.beasts.push(Beast { model: self.own_eyes, first, size: 1.0, tint: Vec3::ONE, at });
            self.beasts.push(Beast { model: self.own_hair, first: first + 2, size: 1.0, tint: Vec3::ONE, at });
        }
        self.pieces.clear();
        let white = Vec3::ONE;
        self.pieces.push(Piece { model: self.ship, at: wreck::middle(&self.site), size: 1.0, turn: wreck::turn(), tint: white });
        for (what, at, turn) in self.finds.seen() {
            self.pieces.push(Piece { model: self.first_find + what, at, size: if what == 2 || what == 3 { 1.5 } else { 1.0 }, turn, tint: white });
            if what == CHEST {
                let open = Quat::from_rotation_x(-1.9 * ease(0.0, 1.0, self.finds.lid));
                self.pieces.push(Piece { model: self.first_find + THINGS.len(), at: at + turn * HINGE, size: 1.0, turn: turn * open, tint: white });
            }
        }
        self.motes.clear();
        // each side of the surface has its own
        self.motes.extend(self.specks.iter().filter(|s| (s.kind == 2.0 || s.kind == 3.0) != eye.under).map(|s| {
            let left = (1.0 - s.age / s.lasts).clamp(0.0, 1.0);
            Mote { at: (s.at + s.vel * late).to_array(), radius: s.size, kind: s.kind, strength: if s.kind == 0.0 { 1.0 } else { s.strength * left * ease(0.0, if s.kind == 2.0 { 0.04 } else { 0.15 }, s.age) }, luck: s.luck, flat: if s.kind == 0.0 { ease(0.004, 0.012, s.size) } else { 0.0 } }
        }));
        self.motes.sort_unstable_by(|a, b| Vec3::from(b.at).distance_squared(eye.at).total_cmp(&Vec3::from(a.at).distance_squared(eye.at)));
        let ends = self.figure.ends();
        let v = self.diver.vel;
        let mut push = vec![Push { at: ends[0], wide: 0.75, vel: v * 0.8 }, Push { at: ends[1], wide: 0.45, vel: v * 1.1 }, Push { at: ends[2], wide: 0.45, vel: v * 1.1 }];
        push.extend(self.sharks.all.iter().filter(|s| s.body.at().distance(eye.at) < 30.0).map(|s| { let (w, f) = s.body.mover.way(); Push { at: s.body.at(), wide: 0.9, vel: w * f * 0.8 } }));
        // the eye gets used to the dark
        let deep = (-eye.at.y).max(0.0);
        let want = (deep * 0.030).exp().min(2.6);
        self.glare += (want - self.glare) * if dt <= 0.0 { 1.0 } else { 1.0 - (-dt * 0.9).exp() };
        let lamp = self.figure.eyes().1 + gone;
        look.draw_under(
            out,
            size,
            &Under {
                time: self.time + self.ahead,
                eye,
                exposure: self.glare * (1.0 - self.faint.clamp(0.0, 1.0)).powi(2),
                focus: eye.at + (eye.to - eye.at).normalize_or(Vec3::X) * 8.0,
                lamp,
                beam: self.aim,
                lamp_power: f32::from(u8::from(self.lamp)),
                site: &self.site,
                pieces: &self.pieces,
                beasts: &self.beasts,
                bones: &self.bones,
                motes: &self.motes,
                film: self.blood.film(),
                push: &push,
            },
        );
    }

    /// Air left in the tank, 0 to 1.
    #[must_use]
    pub fn air(&self) -> f32 {
        (self.diver.air / TANK).clamp(0.0, 1.0)
    }

    /// What the hand can do here, in words.
    #[must_use]
    pub fn hint(&self) -> Option<String> {
        let near = self.diver.at + self.diver.ahead() * 0.6 - Vec3::Y * 0.2;
        let f = &self.finds.all[self.finds.reach(near)?];
        Some(match f.state {
            finds::State::Buried => "Dig".into(),
            _ if f.what == CHEST => "Open the chest".into(),
            _ => format!("Take the {}", THINGS[f.what].name.to_lowercase()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec2;

    #[test]
    fn a_dive_from_the_top_to_a_bite_and_back() {
        let start = Vec3::new(-22.0, -7.0, 34.0);
        let mut d = Dive::new("Luca", 200, 0.3, start).expect("a dive");
        let go = Hands { go: Vec2::Y, aim: Vec3::new(0.3, -0.1, -1.0).normalize(), ..Default::default() };
        for _ in 0..120 * 5 {
            d.step(&go, &Buttons::default());
        }
        assert!(d.diver.at.distance(start) > 4.0 && d.air() < 1.0 && !d.vitals.dead);
        assert!(!d.specks.is_empty() && d.cues.iter().any(|c| matches!(c, Cue::Bubbles(_))));
        // a shark right behind, and the spear into it
        let at = d.muzzle() + go.aim * 4.0;
        d.sharks.all[0].body.mover.put(at);
        let aims = Buttons { draw: true, ..Default::default() };
        for _ in 0..90 {
            let me = d.muzzle();
            d.sharks.all[0].body.mover.put(me + d.aim * 4.0);
            d.step(&go, &aims);
        }
        let blood = d.sharks.scents.len();
        d.step(&go, &Buttons { fire: true, ..aims });
        for _ in 0..60 {
            d.step(&go, &aims);
        }
        assert!(d.sharks.all[0].body.health < 100.0, "missed");
        assert!(d.sharks.scents.len() > blood && d.sharks.all[0].hurt > 0.3);
        // to die is not the end
        d.hurt(500.0, HitBone::Head, 1.0);
        for _ in 0..120 * 5 {
            d.step(&go, &Buttons::default());
        }
        assert!(!d.vitals.dead && d.vitals.health > 90.0);
    }
}

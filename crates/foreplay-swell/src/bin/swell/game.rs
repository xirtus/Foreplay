// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The ride, the surfer on it and the spray off the rail, a step at a time.
use bevy_math::Vec3;
use std::collections::VecDeque;
use foreplay_swell::between::Pace;
use foreplay_swell::body::Body;
use foreplay_swell::flock::Flock;
use foreplay_swell::look::{AIR_EYES, Bone, Burst, Corner, EACH, Eye, Herd, Look, Moment, TRAIL, WAKE};
use foreplay_swell::pod::Pod;
use foreplay_swell::ride::{Controls, Event, Pilot, Ride, STEP, State};
use foreplay_swell::surfer::Surfer;
use foreplay_swell::wave::Wave;

pub struct Game {
    pub wave: Wave,
    pub ride: Ride,
    pub pilot: Pilot,
    pub time: f32,
    pub events: Vec<Event>,
    pub pod: Pod,
    pub flock: Flock,
    pub body: Body,
    trail: [Burst; TRAIL],
    next: usize,
    wake: VecDeque<[f32; 4]>,
    foam: Vec<[f32; 4]>,
    bones: Vec<Bone>,
    herds: Vec<Herd>,
    count: u32,
    beside: f32,
    /// Seconds since the last step, which the picture is ahead of it.
    pub ahead: f32,
    pub pace: Pace,
    /// Where the ride was when the surfer took their pose.
    posed: Vec3,
}

impl Game {
    /// `paddle`: in front of the wave on the belly, or else up and riding.
    pub fn new(wave: Wave, time: f32, pilot: Pilot, paddle: bool) -> Self {
        let ride = if paddle { Ride::paddle(&wave, time) } else { Ride::start(&wave, time, 9.0) };
        let beside = wave.peel * time;
        let flock = Flock::new(&wave, time);
        let posed = ride.at;
        Self { ahead: 0.0, pace: Pace::default(), posed, flock, herds: Vec::new(), wave, ride, pilot, time, events: Vec::new(), pod: Pod::new(4, 2), body: Body::new().expect("Oxide's own tables"), trail: [Burst { when: -100.0, ..Default::default() }; TRAIL], next: 0, wake: VecDeque::new(), foam: Vec::new(), bones: Vec::new(), count: 0, beside }
    }

    /// Hands the skins of all animals to the picture, once.
    pub fn dress(&self, look: &mut Look, surfer: &Surfer) {
        look.set_sight(&surfer.sight.eye);
        let (skin, index) = self.pod.skin();
        look.add_animal(&skin, &index);
        for (skin, index) in self.flock.skins() {
            look.add_animal(&skin, &index);
        }
        let (balls, index) = surfer.head(AIR_EYES.len());
        look.add_animal(&balls, &index);
    }

    /// How far the ride has got since the surfer took their pose.
    pub fn gone(&self) -> Vec3 {
        let off = self.ride.at - self.posed;
        // one who was put somewhere else is not drawn on the way there
        if off.length() < 0.5 { off + self.pace.vel * self.ahead } else { Vec3::ZERO }
    }

    /// Moves the surfer's body on to where the ride is now; their eyes and hair go there by themselves.
    pub fn carries(&self, corners: &mut [Corner]) {
        let gone = self.gone();
        for c in corners {
            c.at = (Vec3::from(c.at) + gone).to_array();
        }
    }

    /// All the picture needs to know. The land goes by slower than the ride.
    pub fn moment(&mut self, eye: Eye, surfer: &mut Surfer) -> Moment<'_> {
        self.foam.clear();
        self.foam.extend(self.wake.iter().map(|w| [w[0], w[1], w[2], self.time + self.ahead - w[3]]));
        // birds and dolphins make one step of two
        let t = (self.ahead + if self.count.is_multiple_of(2) { 0.0 } else { STEP }) / (2.0 * STEP);
        let (gone, time) = (self.gone(), self.time + self.ahead);
        self.bones = self.pod.bones(t);
        self.herds.clear();
        self.herds.push(Herd { skin: 0, many: self.bones.len() / EACH });
        self.flock.show(eye.at, t, 1, &mut self.bones, &mut self.herds);
        let r = &self.ride;
        // the eyes go where the turn will
        self.bones.extend(surfer.gaze(self.posed + surfer.looks() + Vec3::Y * 0.6, self.time).map(|[turn, add]| [turn, [add[0] + gone.x, add[1] + gone.y, add[2] + gone.z, add[3]]]));
        self.bones.resize(self.bones.len() + EACH - 3, Bone::default());
        self.herds.push(Herd { skin: 1 + self.flock.dresses(), many: 1 });
        Moment { time, eye, exposure: 1.0, rider: r.at + self.pace.vel * self.ahead + r.up * 0.8, trail: &self.trail, wake: &self.foam, bones: &self.bones, herds: &self.herds, coast: 0.75 * self.wave.peel * time }
    }

    /// One step. Without `controls` the pilot rides.
    pub fn step(&mut self, controls: Option<Controls>, surfer: &mut Surfer) {
        let c = controls.unwrap_or_else(|| self.pilot.steer(&self.ride, &self.wave, self.time));
        let c = self.body.able(&self.ride, c);
        let before = self.events.len();
        let events = &mut self.events;
        self.ride.step(&self.wave, self.time, &c, |e| events.push(e));
        self.body.step(&self.ride, &c, &self.events[before..]);
        self.pace.step(self.ride.at, STEP);
        self.time += STEP;
        self.count += 1;
        if self.count.is_multiple_of(2) {
            surfer.follow(&self.ride, &c, 2.0 * STEP);
            self.posed = self.ride.at;
        }
        if self.count.is_multiple_of(2) {
            // they keep to the wall ahead of the curl, near the rider
            let curl = self.wave.peel * self.time;
            let beside = curl + (self.ride.at.x - curl).clamp(-4.0, 8.0);
            self.beside += (beside - self.beside).clamp(-2.0, 2.0) * (2.0 * STEP * 1.2) + self.wave.peel * 2.0 * STEP;
            let (trail, next, now) = (&mut self.trail, &mut self.next, self.time);
            self.flock.step(&self.wave, self.ride.at, self.time, 2.0 * STEP, |s| {
                for k in 0..3 {
                    let a = k as f32 * 2.094;
                    trail[*next] = Burst { at: s.at, throw: s.vel + Vec3::new(a.cos() * 0.9, 0.6, a.sin() * 0.9), strength: 0.20, when: now };
                    *next = (*next + 1) % TRAIL;
                }
            });
            self.pod.step(&self.wave, self.beside, self.time, 2.0 * STEP, |s| {
                for k in 0..4 {
                    let a = k as f32 * 1.571;
                    trail[*next] = Burst { at: s.at, throw: s.vel * 0.55 + Vec3::new(a.cos() * 1.9, 2.4, a.sin() * 1.9), strength: 0.34, when: now };
                    *next = (*next + 1) % TRAIL;
                }
            });
        }
        if self.count.is_multiple_of(6) {
            let r = &self.ride;
            let calm = self.wave.calm(r.at.x, r.rung, self.time);
            let hard = 0.62 + 0.38 * ((r.push.abs() - 4.0) / 16.0).clamp(0.0, 1.0);
            self.wake.push_front([r.at.x - 0.6 * r.nose.x, calm, if r.state == State::Water { hard } else { 0.0 }, self.time]);
            self.wake.truncate(WAKE);
        }
        if self.count.is_multiple_of(2) && self.ride.state == State::Water {
            // water thrown off the rail that bites, back and up over the face
            let r = &self.ride;
            let across = r.nose.cross(r.up) * r.push.signum();
            let through = r.vel - r.spot.flow;
            let hard = ((r.push.abs() - 4.0) / 22.0).clamp(0.0, 1.0);
            self.trail[self.next] = Burst {
                at: r.at - r.nose * 0.55 - across * 0.12,
                throw: r.vel - through * 0.42 - across * (1.0 + 5.5 * hard) + r.up * (0.8 + 4.2 * hard) + Vec3::Y * 0.6,
                strength: 0.18 + 0.82 * hard,
                when: self.time,
            };
            self.next = (self.next + 1) % TRAIL;
        }
    }
}

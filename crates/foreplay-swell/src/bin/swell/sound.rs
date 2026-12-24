// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The sea out of filtered noise: the roar of the break, the hiss of the board,
//! the hollow ring inside the tube, wind in the air. Under it: the hum of the deep,
//! shrimps that crackle on the reef, one's own breath and heart. Nothing is recorded.
use foreplay_swell::dive::world::{Cue, Dive};
use foreplay_swell::ride::State;
use std::f32::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

const KNOBS: usize = 11;
const VOICES: usize = 28;

/// How loud each part is now.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mix {
    pub roar: f32,
    pub hiss: f32,
    pub tube: f32,
    pub wind: f32,
    pub spray: f32,
    /// To the left (-1) or right (1) the break is.
    pub side: f32,
    pub loud: f32,
    /// How far one is under, how hard air is drawn in, and the heart: loudness and beats a second.
    pub under: f32,
    pub breath: f32,
    pub heart: f32,
    pub rate: f32,
}

impl Mix {
    pub fn of(g: &crate::game::Game, loud: f32) -> Self {
        let r = &g.ride;
        let water = r.state == State::Water;
        let near = (-(r.ahead(&g.wave, g.time) - 1.0).abs() / 11.0).exp();
        let fast = ((r.vel - r.spot.flow).length() / 13.0).clamp(0.0, 1.4);
        Self {
            roar: 0.30 + 0.70 * near,
            hiss: if water { 0.30 * fast * fast } else { 0.0 },
            tube: (r.tube * 1.6).clamp(0.0, 1.0),
            wind: if r.state == State::Air { 0.6 } else { 0.14 * fast },
            spray: if water { ((r.push.abs() - 5.0) / 20.0).clamp(0.0, 1.0) } else if r.state == State::Down { 0.9 } else { 0.0 },
            side: -0.45,
            loud,
            rate: 1.2,
            ..Self::default()
        }
    }

    pub fn dive(d: &Dive, loud: f32) -> Self {
        let under = (d.diver.depth * 3.0 + 0.4).clamp(0.0, 1.0);
        let fear = f32::from(u8::from(d.sharks.danger().is_some())).max(1.0 - d.vitals.health / 60.0).max(d.faint * 1.4).clamp(0.0, 1.0);
        let hard = d.diver.effort;
        Self {
            roar: 0.30 * (1.0 - under),
            hiss: 0.05 * d.diver.vel.length() * under,
            wind: 0.2 * (1.0 - under),
            under,
            // air comes in through the first part of each breath
            breath: if under > 0.5 && d.diver.air > 0.0 && d.diver.breath < 0.40 { (d.diver.breath / 0.40 * std::f32::consts::PI).sin() * (0.6 + 0.3 * hard) } else { 0.0 },
            heart: fear,
            rate: 1.05 + 0.5 * hard.min(1.5) + 0.7 * fear,
            loud,
            ..Self::default()
        }
    }

    fn list(self) -> [f32; KNOBS] {
        [self.roar, self.hiss, self.tube, self.wind, self.spray, self.side, self.loud, self.under, self.breath, self.heart, self.rate]
    }
}

/// A filter that rings at one pitch (state variable, after Hal Chamberlin).
#[derive(Clone, Copy, Default)]
struct Ring {
    low: f32,
    band: f32,
}
impl Ring {
    fn pass(&mut self, x: f32, hz: f32, damp: f32, rate: f32) -> (f32, f32) {
        let f = 2.0 * (std::f32::consts::PI * hz / rate).sin().min(0.7);
        self.low += f * self.band;
        let high = x - self.low - damp * self.band;
        self.band += f * high;
        (self.low, self.band)
    }
}

/// One short sound: a tone that slides and a rush of noise, both dying away.
#[derive(Clone, Copy, Default)]
struct Voice {
    wait: f32,
    age: f32,
    lasts: f32,
    from: f32,
    to: f32,
    tone: f32,
    hiss: f32,
    pitch: f32,
    side: f32,
    turn: f32,
    ring: Ring,
}

impl Voice {
    fn tone(wait: f32, lasts: f32, from: f32, to: f32, loud: f32) -> Self {
        Self { wait, lasts, from, to, tone: loud, pitch: 1000.0, ..Self::default() }
    }

    fn rush(wait: f32, lasts: f32, pitch: f32, loud: f32) -> Self {
        Self { wait, lasts, pitch, hiss: loud, from: 100.0, to: 100.0, ..Self::default() }
    }

    fn next(&mut self, noise: f32, rate: f32) -> [f32; 2] {
        let dt = 1.0 / rate;
        if self.wait > 0.0 {
            self.wait -= dt;
            return [0.0; 2];
        }
        self.age += dt;
        let u = self.age / self.lasts.max(1e-3);
        if u >= 1.0 {
            return [0.0; 2];
        }
        let loud = (self.age / 0.003).min(1.0) * (1.0 - u) * (1.0 - u);
        self.turn = (self.turn + (self.from + (self.to - self.from) * u) * dt).fract();
        let mut v = (self.turn * TAU).sin() * self.tone;
        if self.hiss > 0.0 {
            v += self.ring.pass(noise, self.pitch, 0.9, rate).1 * self.hiss;
        }
        let v = v * loud;
        [v * (1.0 - 0.5 * self.side.max(0.0)), v * (1.0 + 0.5 * self.side.min(0.0))]
    }
}

pub struct Sea {
    rate: f32,
    seed: u32,
    now: [f32; KNOBS],
    clock: f64,
    f: [[Ring; 10]; 2],
    voices: [Voice; VOICES],
    voice: usize,
    beat: f32,
}

impl Sea {
    pub fn new(rate: f32) -> Self {
        Self { rate, seed: 0x9E37_79B9, now: [0.0; KNOBS], clock: 0.0, f: [[Ring::default(); 10]; 2], voices: [Voice { age: 1.0, ..Voice::default() }; VOICES], voice: 0, beat: 0.0 }
    }

    fn say(&mut self, v: Voice) {
        self.voices[self.voice] = v;
        self.voice = (self.voice + 1) % VOICES;
    }

    /// Something happened on the dive.
    pub fn hear(&mut self, c: Cue) {
        match c {
            // a bubble rings the higher the smaller it is (Minnaert), and climbs as it shrinks from the mouth
            Cue::Bubbles(much) => {
                for k in 0..11 {
                    let (a, b) = (self.noise(), self.noise());
                    let hz = 340.0 + 420.0 * (a * 0.5 + 0.5);
                    let mut v = Voice::tone(k as f32 * 0.085 + 0.05 * b.abs(), 0.10 + 0.05 * b.abs(), hz, hz * 1.55, 0.075 * (0.6 + 0.4 * much.min(1.5)));
                    v.side = b * 0.7;
                    self.say(v);
                }
                self.say(Voice::rush(0.0, 1.0, 520.0, 0.10));
            }
            Cue::Shot => {
                self.say(Voice::rush(0.0, 0.10, 1900.0, 0.9));
                self.say(Voice::tone(0.0, 0.22, 190.0, 55.0, 0.75));
                self.say(Voice::rush(0.03, 0.45, 700.0, 0.35));
            }
            Cue::Hit(v) => {
                self.say(Voice::tone(0.0, 0.16, 140.0, 60.0, 0.8 * v));
                self.say(Voice::rush(0.0, 0.12, 500.0, 0.6 * v));
            }
            Cue::Clink(v) => {
                for (hz, l) in [(2130.0, 0.14), (3370.0, 0.10), (5210.0, 0.07)] {
                    self.say(Voice::tone(0.0, 0.32, hz, hz * 0.998, l * v));
                }
            }
            Cue::Ping(near) => self.say(Voice::tone(0.0, 0.055, 940.0 + 760.0 * near, 940.0 + 760.0 * near, 0.05 + 0.10 * near)),
            Cue::Dig => self.say(Voice::rush(0.0, 0.28, 620.0, 0.35)),
            Cue::Find(worth) => {
                let steps: &[f32] = if worth >= 400 { &[523.3, 659.3, 784.0, 1046.5, 1318.5] } else { &[659.3, 880.0, 1318.5] };
                for (k, hz) in steps.iter().enumerate() {
                    self.say(Voice::tone(k as f32 * 0.085, 0.55, *hz, *hz, 0.13));
                    self.say(Voice::tone(k as f32 * 0.085, 0.35, hz * 2.0, hz * 2.0, 0.04));
                }
            }
            Cue::Bite => {
                self.say(Voice::tone(0.0, 0.5, 95.0, 34.0, 1.0));
                self.say(Voice::rush(0.0, 0.35, 330.0, 1.0));
                self.say(Voice::rush(0.06, 0.09, 1500.0, 0.6));
            }
            Cue::Nudge => self.say(Voice::tone(0.0, 0.28, 88.0, 40.0, 0.8)),
            Cue::Rush => {
                self.say(Voice::tone(0.0, 1.3, 38.0, 74.0, 0.7));
                self.say(Voice::rush(0.0, 1.2, 190.0, 0.7));
            }
            Cue::Splash(v) => {
                self.say(Voice::rush(0.0, 0.8, 1300.0, 0.7 * v));
                self.say(Voice::rush(0.05, 1.1, 430.0, 0.6 * v));
            }
            Cue::Home => self.say(Voice::tone(0.0, 0.09, 420.0, 300.0, 0.35)),
        }
    }

    fn noise(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        self.seed as f32 / u32::MAX as f32 * 2.0 - 1.0
    }

    pub fn next(&mut self, goal: &[f32; KNOBS]) -> [f32; 2] {
        let ease = 1.0 - (-1.0 / (0.09 * self.rate)).exp();
        for (n, g) in self.now.iter_mut().zip(goal) {
            *n += (g - *n) * ease;
        }
        self.clock += 1.0 / f64::from(self.rate);
        let t = self.clock as f32;
        let [roar, hiss, tube, wind, spray, side, loud, under, breath, heart, pulse] = self.now;
        // two dull knocks to a beat
        self.beat = (self.beat + pulse / self.rate).fract();
        let knock = |at: f32| { let u = (self.beat - at) * 9.0; if (0.0..1.0).contains(&u) { (u * TAU * 1.6).sin() * (1.0 - u) * (1.0 - u) } else { 0.0 } };
        let thump = (knock(0.0) + 0.7 * knock(0.24)) * heart * 0.55;
        // snapping shrimps: a reef is never silent
        if under > 0.1 && self.noise().abs() < 7.0 / self.rate {
            let (a, b, c) = (self.noise(), self.noise(), self.noise());
            let mut v = Voice::rush(0.0, 0.006 + 0.004 * a.abs(), 3600.0 + 1500.0 * b, 0.16 * under * c.abs());
            v.side = b;
            self.say(v);
        }
        let mut short = [0.0f32; 2];
        for k in 0..VOICES {
            if self.voices[k].age < self.voices[k].lasts {
                let (n, rate) = (self.noise(), self.rate);
                let v = self.voices[k].next(n, rate);
                short[0] += v[0];
                short[1] += v[1];
            }
        }
        // the break breathes: heavy sections land one after the other
        let beat = 0.72 + 0.20 * (t * 0.83 * TAU * 0.31).sin() + 0.14 * (t * 0.55 + 1.0).sin() * (t * 2.3).sin();
        let mut out = [0.0; 2];
        for (ear, o) in out.iter_mut().enumerate() {
            let n = [self.noise(), self.noise(), self.noise()];
            let rate = self.rate;
            let f = &mut self.f[ear];
            let deep = f[0].pass(n[0], 95.0, 1.1, rate).0 * 5.5;
            let body = f[1].pass(n[0], 420.0 + 120.0 * beat, 1.5, rate).0 * 1.5;
            let fizz = f[2].pass(n[1], 3400.0, 1.2, rate).1 * 0.30;
            let lap = f[3].pass(n[1], 5200.0 + 900.0 * hiss, 1.0, rate).1 * 0.55;
            // the tube is a pipe a metre or two wide: it rings low, and shuts the highs out
            let pipe = f[4].pass(n[0], 128.0, 0.16, rate).1 * 0.95 + f[5].pass(n[0], 251.0, 0.22, rate).1 * 0.42;
            let air = f[6].pass(n[2], 640.0 + 380.0 * wind, 0.7, rate).1 * 0.30;
            let hum = f[7].pass(n[0], 70.0, 1.0, rate).0 * 3.0 + f[8].pass(n[0], 210.0, 1.3, rate).0 * 0.7;
            let draw = f[9].pass(n[2], 1650.0 + 500.0 * breath, 0.55, rate).1 * 0.42;
            let turned = if ear == 0 { 1.0 - side.max(0.0) * 0.6 } else { 1.0 + side.min(0.0) * 0.6 };
            let open = 1.0 - 0.45 * tube;
            *o = ((deep + body + fizz * open) * roar * beat * turned + lap * (hiss + spray * 1.3) + body * spray * 0.7 + pipe * tube + air * wind + hum * under * (0.30 + 0.05 * beat) + draw * breath * under + thump + short[ear]) * loud;
            *o = (*o * 0.75).tanh() * 0.85;
        }
        out
    }
}

/// Plays until it is dropped.
pub struct Speaker {
    _stream: cpal::Stream,
    knobs: Arc<[AtomicU32; KNOBS]>,
    cues: std::sync::mpsc::Sender<Cue>,
}

impl Speaker {
    /// None where there is nothing to play on.
    pub fn new() -> Option<Self> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        let d = cpal::default_host().default_output_device()?;
        let c = d.default_output_config().ok()?;
        let config = cpal::StreamConfig { channels: c.channels(), sample_rate: c.sample_rate(), buffer_size: cpal::BufferSize::Default };
        let channels = usize::from(config.channels).max(1);
        let mut sea = Sea::new(config.sample_rate as f32);
        let knobs: Arc<[AtomicU32; KNOBS]> = Arc::default();
        let read = Arc::clone(&knobs);
        let (cues, heard) = std::sync::mpsc::channel();
        let stream = d
            .build_output_stream(
                config,
                move |out: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    let goal = std::array::from_fn(|k| f32::from_bits(read[k].load(Ordering::Relaxed)));
                    while let Ok(c) = heard.try_recv() {
                        sea.hear(c);
                    }
                    for frame in out.chunks_mut(channels) {
                        let s = sea.next(&goal);
                        for (k, o) in frame.iter_mut().enumerate() {
                            *o = if channels == 1 { (s[0] + s[1]) * 0.5 } else { s.get(k).copied().unwrap_or(0.0) };
                        }
                    }
                },
                |_| {},
                None,
            )
            .ok()?;
        stream.play().ok()?;
        Some(Self { _stream: stream, knobs, cues })
    }

    pub fn hear(&self, c: Cue) {
        // a stream that stopped has nobody to tell
        let _ = self.cues.send(c);
    }

    pub fn set(&self, m: Mix) {
        for (k, v) in self.knobs.iter().zip(m.list()) {
            k.store(v.to_bits(), Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sea_is_heard_and_never_clips() {
        let mut sea = Sea::new(48_000.0);
        let loudest = Mix { roar: 1.0, hiss: 1.0, tube: 1.0, wind: 1.0, spray: 1.0, side: -0.45, loud: 1.0, under: 1.0, breath: 1.0, heart: 1.0, rate: 2.0 }.list();
        let mut sum = 0.0;
        for c in [Cue::Bubbles(1.0), Cue::Shot, Cue::Hit(1.0), Cue::Bite, Cue::Find(900), Cue::Splash(1.0)] {
            sea.hear(c);
        }
        for _ in 0..96_000 {
            let s = sea.next(&loudest);
            assert!(s.iter().all(|v| v.abs() < 1.0));
            sum += s[0] * s[0];
        }
        let rms = (sum / 96_000.0).sqrt();
        assert!((0.08..0.7).contains(&rms), "rms {rms}");
        let quiet = Mix::default().list();
        for _ in 0..96_000 {
            sea.next(&quiet);
        }
        assert!(sea.next(&quiet)[0].abs() < 1e-3);
    }
}

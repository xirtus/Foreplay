// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The sea out of filtered noise: the roar of the break, the hiss of the board,
//! the hollow ring inside the tube, wind in the air. Nothing is recorded.
use foreplay_swell::ride::State;
use std::f32::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

const KNOBS: usize = 7;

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
        }
    }

    fn list(self) -> [f32; KNOBS] {
        [self.roar, self.hiss, self.tube, self.wind, self.spray, self.side, self.loud]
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

pub struct Sea {
    rate: f32,
    seed: u32,
    now: [f32; KNOBS],
    clock: f64,
    f: [[Ring; 7]; 2],
}

impl Sea {
    pub fn new(rate: f32) -> Self {
        Self { rate, seed: 0x9E37_79B9, now: [0.0; KNOBS], clock: 0.0, f: [[Ring::default(); 7]; 2] }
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
        let [roar, hiss, tube, wind, spray, side, loud] = self.now;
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
            let turned = if ear == 0 { 1.0 - side.max(0.0) * 0.6 } else { 1.0 + side.min(0.0) * 0.6 };
            let open = 1.0 - 0.45 * tube;
            *o = ((deep + body + fizz * open) * roar * beat * turned + lap * (hiss + spray * 1.3) + body * spray * 0.7 + pipe * tube + air * wind) * loud;
            *o = (*o * 0.75).tanh() * 0.85;
        }
        out
    }
}

/// Plays until it is dropped.
pub struct Speaker {
    _stream: cpal::Stream,
    knobs: Arc<[AtomicU32; KNOBS]>,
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
        let stream = d
            .build_output_stream(
                config,
                move |out: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    let goal = std::array::from_fn(|k| f32::from_bits(read[k].load(Ordering::Relaxed)));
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
        Some(Self { _stream: stream, knobs })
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
        let loudest = Mix { roar: 1.0, hiss: 1.0, tube: 1.0, wind: 1.0, spray: 1.0, side: -0.45, loud: 1.0 }.list();
        let mut sum = 0.0;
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

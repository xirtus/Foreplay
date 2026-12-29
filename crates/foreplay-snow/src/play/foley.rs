//! Synthesised foley. Snow is many tiny breaks: a cloud of short band-passed clicks whose pitch,
//! density and length follow temperature, load and speed. Nothing is sampled. A port of the browser
//! version's Web Audio foley: every sound is rendered whole when it starts (they are all under half a
//! second) and mixed with a quiet wind bed.
use super::Event;
use bevy_math::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// A sound being played: stereo samples and how far along it is.
#[derive(Debug)]
struct Clip {
    l: Vec<f32>,
    r: Vec<f32>,
    at: usize,
}
/// Sounds handed from the thread that starts them to the one that plays them.
#[derive(Debug, Default)]
pub struct Started(Vec<Clip>);
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Band,
    Low,
}
/// A second-order filter (Robert Bristow-Johnson's cookbook).
#[derive(Clone, Copy, Debug, Default)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    x: [f32; 2],
    y: [f32; 2],
}
impl Biquad {
    fn set(&mut self, kind: Kind, f: f32, q: f32, rate: f32) {
        let w = TAU * (f / rate).clamp(1e-4, 0.49);
        let (s, c) = w.sin_cos();
        let al = s / (2.0 * q.max(1e-3));
        let a0 = 1.0 + al;
        (self.b, self.a) = match kind {
            Kind::Band => ([al / a0, 0.0, -al / a0], [-2.0 * c / a0, (1.0 - al) / a0]),
            Kind::Low => {
                let k = (1.0 - c) / 2.0;
                (
                    [k / a0, 2.0 * k / a0, k / a0],
                    [-2.0 * c / a0, (1.0 - al) / a0],
                )
            }
        };
    }
    fn run(&mut self, x: f32) -> f32 {
        let y = self.b[0] * x + self.b[1] * self.x[0] + self.b[2] * self.x[1]
            - self.a[0] * self.y[0]
            - self.a[1] * self.y[1];
        self.x = [x, self.x[0]];
        self.y = [y, self.y[0]];
        y
    }
}
#[derive(Debug)]
pub struct Foley {
    pub rate: f32,
    pub on: bool,
    /// air temperature, which changes how snow sounds
    pub temp: f32,
    clips: Vec<Clip>,
    seed: u32,
    wind: Biquad,
    wind_gain: f32,
    wind_target: f32,
    t: f32,
    n: u64,
}
impl Foley {
    pub fn new(rate: f32) -> Foley {
        Foley {
            rate,
            on: true,
            temp: -4.0,
            clips: vec![],
            seed: 0x9e37_79b9,
            wind: Biquad::default(),
            wind_gain: 1.0,
            wind_target: 1.0,
            t: 0.0,
            n: 0,
        }
    }
    fn rnd(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        (self.seed >> 8) as f32 / (1u32 << 24) as f32
    }
    fn play(&mut self, mono: Vec<f32>, pan: f32) {
        // equal-power pan
        let a = (pan.clamp(-1.0, 1.0) + 1.0) * PI / 4.0;
        let (gl, gr) = (a.cos(), a.sin());
        let l = mono.iter().map(|s| s * gl).collect();
        let r = mono.iter().map(|s| s * gr).collect();
        self.clips.push(Clip { l, r, at: 0 });
    }
    /// A burst of `n` clicks over `len` seconds, band-passed round `f0`.
    #[allow(clippy::too_many_arguments)]
    fn crunch(&mut self, vol: f32, len: f32, f0: f32, spread: f32, n: usize, q: f32, pan: f32) {
        if !self.on || vol < 0.004 {
            return;
        }
        let total = ((len + 0.05) * self.rate).ceil() as usize;
        let mut d = vec![0.0f32; total];
        for _ in 0..n {
            let u = self.rnd();
            let at = (u * u * len * self.rate) as usize;
            let a = (0.25 + 0.75 * self.rnd()) * (1.0 - u * 0.7);
            // clicks a few milliseconds long, as at 44.1 kHz in the browser
            let k = (30.0 + self.rnd() * 190.0) * self.rate / 44100.0;
            let mut j = 0;
            while (j as f32) < k * 6.0 && at + j < total {
                d[at + j] += (self.rnd() * 2.0 - 1.0) * a * (-(j as f32) / k).exp();
                j += 1;
            }
        }
        let mut f = Biquad::default();
        let fc = f0 * (1.0 + spread * (self.rnd() - 0.5));
        f.set(Kind::Band, fc, q * 0.4, self.rate);
        for s in d.iter_mut() {
            *s = f.run(*s) * vol;
        }
        self.play(d, pan);
    }
    /// Noise through a filter that slides from `f0` to `f1` while it fades over `len` seconds.
    #[allow(clippy::too_many_arguments)]
    fn tone(&mut self, vol: f32, f0: f32, f1: f32, len: f32, q: f32, kind: Kind, pan: f32) {
        if !self.on {
            return;
        }
        let n = ((len + 0.02) * self.rate) as usize;
        let mut d = Vec::with_capacity(n);
        let mut f = Biquad::default();
        let f1 = f1.max(30.0);
        for i in 0..n {
            let t = i as f32 / self.rate;
            if i % 32 == 0 {
                let fc = f0 * (f1 / f0).powf((t / len).min(1.0));
                f.set(kind, fc, q, self.rate);
            }
            let env = if t < 0.006 {
                t / 0.006
            } else {
                (0.0005f32 / 1.0).powf(((t - 0.006) / (len - 0.006).max(1e-3)).min(1.0))
            };
            let x = self.rnd() * 2.0 - 1.0;
            d.push(f.run(x) * vol * env);
        }
        self.play(d, pan);
    }
    /// A footfall that sank `sink` metres, through a crust if `broke`.
    pub fn step(&mut self, sink: f32, broke: f32, vol: f32, pan: f32) {
        let cold = ((-self.temp - 6.0) / 10.0).clamp(0.0, 1.0);
        let wet = ((self.temp + 0.5) / 2.5).clamp(0.0, 1.0);
        let n = (40.0 + sink * 160.0) as usize;
        self.crunch(
            0.5 * vol,
            0.16 + sink * 0.5,
            900.0 + cold * 900.0 - wet * 500.0,
            0.4,
            n,
            2.0,
            pan,
        );
        if cold > 0.1 {
            // the squeak of very cold snow
            let l = 0.12 + sink * 0.2;
            self.tone(
                0.10 * vol * cold,
                2300.0 + 600.0 * cold,
                2900.0 + 500.0 * cold,
                l,
                16.0,
                Kind::Band,
                pan,
            );
        }
        if wet > 0.1 {
            self.tone(0.35 * vol * wet, 700.0, 160.0, 0.18, 1.2, Kind::Low, pan);
        }
        if broke > 0.1 {
            self.tone(0.5 * vol, 3400.0, 900.0, 0.05, 3.0, Kind::Band, pan);
            self.crunch(0.6 * vol, 0.10, 3000.0, 0.4, 16, 4.0, pan);
        }
    }
    pub fn scoop(&mut self, v: f32) {
        self.crunch(0.42 * v, 0.26, 1500.0, 0.4, 150, 1.4, 0.0);
        self.tone(0.10 * v, 2600.0, 900.0, 0.28, 0.8, Kind::Band, 0.0);
    }
    pub fn pat(&mut self, v: f32) {
        self.crunch(0.32 * v, 0.07, 620.0, 0.3, 45, 1.6, 0.0);
        self.tone(0.18 * v, 240.0, 90.0, 0.07, 1.0, Kind::Low, 0.0);
        if self.temp < -7.0 {
            self.tone(0.05 * v, 2600.0, 3100.0, 0.08, 18.0, Kind::Band, 0.0);
        }
    }
    pub fn whoosh(&mut self, v: f32) {
        self.tone(0.16 * v, 500.0, 1500.0, 0.20, 0.9, Kind::Band, 0.0);
    }
    pub fn hit(&mut self, wood: bool, body: bool, v: f32, pan: f32) {
        let (f, low, len) = if wood {
            (700.0, 330.0, 0.14)
        } else {
            (1300.0, 190.0, 0.09)
        };
        self.crunch(0.7 * v, 0.16, f, 0.4, 130, 1.4, pan);
        self.tone(
            if wood { 0.7 } else { 0.35 } * v,
            low,
            70.0,
            len,
            2.5,
            Kind::Low,
            pan,
        );
        if body {
            self.tone(0.4 * v, 150.0, 60.0, 0.12, 1.0, Kind::Low, pan);
        }
    }
    pub fn scrape(&mut self, v: f32) {
        self.tone(0.13 * v, 3900.0, 3100.0, 0.35, 7.0, Kind::Band, 0.0);
        self.tone(0.10 * v, 1700.0, 1300.0, 0.35, 5.0, Kind::Band, 0.0);
        self.crunch(0.3 * v, 0.35, 1200.0, 0.3, 150, 1.5, 0.0);
    }
    /// Ice set on ice: a ring of three partials.
    pub fn ice(&mut self, v: f32) {
        for f in [1870.0, 2650.0, 4120.0] {
            self.tone(0.12 * v, f, f * 0.99, 0.22, 60.0, Kind::Band, 0.0);
        }
        self.crunch(0.2 * v, 0.05, 3000.0, 0.2, 12, 4.0, 0.0);
    }
    /// A bell-like note at `f` hertz after `wait` seconds: a rival knocked down.
    pub fn chime(&mut self, f: f32, v: f32, wait: f32) {
        if !self.on {
            return;
        }
        let (n, pad) = ((0.5 * self.rate) as usize, (wait * self.rate) as usize);
        let mut d = vec![0.0f32; pad];
        for i in 0..n {
            let t = i as f32 / self.rate;
            let env = (t / 0.004).min(1.0) * (-t * 7.0).exp();
            d.push(((TAU * f * t).sin() + 0.3 * (TAU * 2.01 * f * t).sin()) * 0.11 * v * env);
        }
        self.play(d, 0.0);
    }
    /// What the walker's last update did, heard from `eye` turned by `turn`.
    pub fn hear(&mut self, events: &[Event], eye: Vec3, turn: Quat) {
        let right = turn * Vec3::X;
        for e in events {
            match *e {
                Event::Step { sink, crust } => {
                    let side = if self.rnd() < 0.5 { -0.15 } else { 0.15 };
                    self.step(sink, crust, 1.0, side)
                }
                Event::Scoop(a) => {
                    self.scoop(a);
                    if a > 1.5 {
                        self.scrape(0.5);
                    }
                }
                Event::Pat(a) => self.pat(a),
                Event::Throw(a) => self.whoosh(a),
                Event::Ice(a) => self.ice(a),
                Event::Hit {
                    p,
                    speed,
                    board,
                    wood,
                } => {
                    let d = p - eye;
                    let far = 1.0 / (1.0 + d.length() * 0.12);
                    let pan = d.normalize_or(Vec3::NEG_Z).dot(right);
                    let v = (speed / 18.0).clamp(0.15, 1.0) * far;
                    self.hit(wood || board, false, v, pan);
                }
                Event::Struck { who, by, part, .. } => {
                    if who == 0 {
                        self.hit(false, true, 0.9, 0.0);
                    } else if by == 0 {
                        self.pat(if part == 0 { 1.6 } else { 0.9 });
                    }
                }
                Event::Down { who, by } => {
                    if by == 0 && who != 0 {
                        self.chime(660.0, 1.0, 0.0);
                        self.chime(990.0, 1.0, 0.09);
                    }
                }
                Event::Won { by } => {
                    let v = if by == 0 { 1.2 } else { 0.6 };
                    for (k, f) in [523.0, 659.0, 784.0].into_iter().enumerate() {
                        self.chime(f, v, k as f32 * 0.13);
                    }
                }
            }
        }
    }
    /// Air speed beside the listener, in m/s. Match the quiet clearing at 0.6 m/s.
    pub fn set_wind(&mut self, speed: f32) {
        if speed.is_finite() {
            self.wind_target = (speed / 0.6).clamp(0.0, 2.0);
        }
    }

    /// Mix into interleaved stereo `out`, adding the wind bed under everything.
    pub fn mix(&mut self, out: &mut [f32]) {
        // louder than the browser's 0.7: its compressor made up the level
        let gain = if self.on { 2.2 } else { 0.0 };
        for fr in out.chunks_exact_mut(2) {
            // wind: band-passed noise whose centre drifts slowly
            if self.n.is_multiple_of(32) {
                let f = 320.0 + 170.0 * (TAU * 0.11 * self.t).sin();
                self.wind.set(Kind::Band, f, 0.8, self.rate);
            }
            self.n += 1;
            self.t += 1.0 / self.rate;
            let x = self.rnd() * 2.0 - 1.0;
            self.wind_gain += (self.wind_target - self.wind_gain) * (20.0 / self.rate).min(1.0);
            let w = self.wind.run(x) * 0.035 * self.wind_gain;
            fr[0] = w;
            fr[1] = w;
        }
        for c in &mut self.clips {
            for (fr, (l, r)) in out
                .chunks_exact_mut(2)
                .zip(c.l[c.at..].iter().zip(&c.r[c.at..]))
            {
                fr[0] += l;
                fr[1] += r;
            }
            c.at = (c.at + out.len() / 2).min(c.l.len());
        }
        self.clips.retain(|c| c.at < c.l.len());
        // a soft limit in place of the browser's compressor
        for s in out.iter_mut() {
            *s = (*s * gain * 1.4).tanh() / 1.4;
        }
    }
    /// Sounds started since the last call, to be mixed elsewhere (the audio thread's own `Foley`).
    pub fn take(&mut self) -> Started {
        Started(std::mem::take(&mut self.clips))
    }
    pub fn give(&mut self, s: Started) {
        self.clips.extend(s.0);
    }
    /// Sounds still playing.
    pub fn playing(&self) -> usize {
        self.clips.len()
    }
}
/// 16-bit stereo WAV of interleaved samples.
pub fn wav(samples: &[f32], rate: u32) -> Vec<u8> {
    let n = samples.len() as u32 * 2;
    let mut b = Vec::with_capacity(44 + n as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + n).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 4).to_le_bytes());
    b.extend_from_slice(&4u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&n.to_le_bytes());
    for s in samples {
        b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wind_bed_follows_air_speed_without_a_step() {
        let power = |speed| {
            let mut f = Foley::new(48000.0);
            f.set_wind(speed);
            let mut stereo = vec![0.0; 48000];
            f.mix(&mut stereo);
            stereo[24000..].iter().map(|s| s * s).sum::<f32>()
        };
        assert!(power(0.0) < power(0.6) * 0.001);
        assert!(power(1.2) > power(0.6) * 3.0);
    }

    #[test]
    fn each_sound_is_heard_and_ends() {
        let mut f = Foley::new(48000.0);
        let mut out = vec![0.0f32; 4800 * 2];
        f.mix(&mut out);
        let bed = out.iter().map(|s| s * s).sum::<f32>();
        f.step(0.2, 0.5, 1.0, 0.3);
        f.scoop(1.0);
        f.pat(1.0);
        f.whoosh(1.0);
        f.hit(true, false, 1.0, -0.5);
        f.scrape(1.0);
        f.ice(1.0);
        assert!(f.playing() > 10);
        f.mix(&mut out);
        let loud = out.iter().map(|s| s * s).sum::<f32>();
        assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert!(
            loud > bed * 20.0,
            "sounds rise over the wind: {loud} vs {bed}"
        );
        for _ in 0..10 {
            f.mix(&mut out);
        }
        assert_eq!(f.playing(), 0, "every sound ends within a second");
        let w = wav(&out, 48000);
        assert_eq!(w.len(), 44 + out.len() * 2);
    }
}

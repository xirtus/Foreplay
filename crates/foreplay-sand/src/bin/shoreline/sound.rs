//! A beach made of filtered noise. The surf follows the live waves and every squelch follows how wet the
//! sand is. Nothing is sampled.
use foreplay_sand::play::Sound;
use std::f32::consts::{PI, TAU};
use std::sync::{Arc, mpsc};

/// Plays what it is told until it is dropped.
pub struct Speaker {
    // the stream stops when this goes
    _stream: cpal::Stream,
    to: mpsc::SyncSender<Order>,
    make: Maker,
    pub on: bool,
}
impl Speaker {
    /// None where there is nothing to play on.
    pub fn new() -> Option<Speaker> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        let d = cpal::default_host().default_output_device()?;
        let c = d.default_output_config().ok()?;
        let config = cpal::StreamConfig {
            channels: c.channels(),
            sample_rate: c.sample_rate(),
            buffer_size: cpal::BufferSize::Default,
        };
        let (channels, rate) = (usize::from(config.channels), config.sample_rate as f32);
        if channels == 0 {
            return None;
        }
        let (to, from) = mpsc::sync_channel(256);
        let mut m = Mixer::new(rate);
        let stream = d
            .build_output_stream(
                config,
                move |out: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    while let Ok(o) = from.try_recv() {
                        m.obey(o);
                    }
                    for frame in out.chunks_mut(channels) {
                        let s = m.next();
                        match frame {
                            [one] => *one = (s[0] + s[1]) * 0.5,
                            [l, r, rest @ ..] => {
                                (*l, *r) = (s[0], s[1]);
                                rest.fill(0.0);
                            }
                            [] => {}
                        }
                    }
                },
                |_| {},
                None,
            )
            .ok()?;
        stream.play().ok()?;
        Some(Speaker {
            _stream: stream,
            to,
            make: Maker::new(rate),
            on: true,
        })
    }
    pub fn set(&mut self, on: bool) {
        self.on = on;
        let _ = self.to.try_send(Order::Loud(if on { 1.0 } else { 0.0 }));
    }
    /// `dt`: seconds since the last call.
    pub fn hear(&mut self, all: &[Sound], dt: f32) {
        if !self.on {
            return;
        }
        let to = &self.to;
        self.make.hear(all, dt, &mut |o| {
            // a full queue means the card is not taking anything: let it go
            let _ = to.try_send(o);
        });
    }
}

#[derive(Debug)]
enum Order {
    Loud(f32),
    /// loudness of the four layers, then the pitch of the second and third
    Sea([f32; 4], [f32; 2]),
    Voice(Box<Voice>),
}
#[derive(Clone, Copy, Debug)]
enum Kind {
    Low,
    High,
    Band,
}
/// Two poles and two zeros, tuned as a browser tunes its filters.
#[derive(Clone, Copy, Debug)]
struct Filter {
    kind: Kind,
    q: f32,
    rate: f32,
    c: [f32; 5],
    x: [f32; 2],
    y: [f32; 2],
}
impl Filter {
    fn new(kind: Kind, f: f32, q: f32, rate: f32) -> Filter {
        let mut s = Filter {
            kind,
            q,
            rate,
            c: [0.0; 5],
            x: [0.0; 2],
            y: [0.0; 2],
        };
        s.tune(f);
        s
    }
    fn tune(&mut self, f: f32) {
        let w = TAU * (f / self.rate).clamp(1e-4, 0.49);
        let (s, c) = w.sin_cos();
        let q = match self.kind {
            Kind::Band => self.q,
            // for these two it is given in decibels
            _ => 10f32.powf(self.q / 20.0),
        };
        let a = s / (2.0 * q);
        let b = match self.kind {
            Kind::Low => [(1.0 - c) * 0.5, 1.0 - c, (1.0 - c) * 0.5],
            Kind::High => [(1.0 + c) * 0.5, -1.0 - c, (1.0 + c) * 0.5],
            Kind::Band => [a, 0.0, -a],
        };
        let n = 1.0 / (1.0 + a);
        self.c = [b[0] * n, b[1] * n, b[2] * n, -2.0 * c * n, (1.0 - a) * n];
    }
    fn run(&mut self, x: f32) -> f32 {
        let c = &self.c;
        let y =
            c[0] * x + c[1] * self.x[0] + c[2] * self.x[1] - c[3] * self.y[0] - c[4] * self.y[1];
        self.x = [x, self.x[0]];
        self.y = [y, self.y[0]];
        y
    }
}
#[derive(Clone, Copy, Debug)]
enum Source {
    /// from here in the endless noise
    Noise(usize),
    Saw(f32),
    Sine(f32),
    /// grain on grain, already made
    Ready,
}
/// One sound with a beginning and an end.
#[derive(Debug)]
struct Voice {
    source: Source,
    own: Vec<f32>,
    filter: Option<Filter>,
    /// the pitch goes from the first to the last in even steps of the ear: (seconds, hertz)
    glide: [(f32, f32); 3],
    /// the glide moves the filter; otherwise it moves the source
    sweeps: bool,
    loud: f32,
    rise: f32,
    /// what is left of the loudness at the end; 0 keeps it even
    left: f32,
    len: f32,
    pan: f32,
    /// samples so far; below 0 it has yet to begin
    n: i64,
}
impl Voice {
    fn pitch(&self, t: f32) -> f32 {
        let [a, b, c] = self.glide;
        let (p, q) = if t < b.0 { (a, b) } else { (b, c) };
        let k = ((t - p.0) / (q.0 - p.0).max(1e-4)).clamp(0.0, 1.0);
        p.1 * (q.1 / p.1).powf(k)
    }
    /// None when it is over.
    fn next(&mut self, noise: &[f32], rate: f32) -> Option<f32> {
        self.n += 1;
        if self.n <= 0 {
            return Some(0.0);
        }
        let i = self.n as usize - 1;
        let t = i as f32 / rate;
        if t >= self.len {
            return None;
        }
        if self.sweeps
            && i.is_multiple_of(32)
            && let f = self.pitch(t)
            && let Some(q) = &mut self.filter
        {
            q.tune(f);
        }
        let f = self.pitch(t);
        let x = match &mut self.source {
            Source::Noise(at) => noise[(*at + i) % noise.len()],
            Source::Ready => self.own.get(i).copied()?,
            Source::Saw(p) => {
                *p = (*p + f / rate).fract();
                *p * 2.0 - 1.0
            }
            Source::Sine(p) => {
                *p = (*p + f / rate).fract();
                (*p * TAU).sin()
            }
        };
        let x = self.filter.as_mut().map_or(x, |q| q.run(x));
        let e = if t < self.rise {
            t / self.rise
        } else if self.left > 0.0 {
            (self.left / self.loud.max(1e-4))
                .min(1.0)
                .powf((t - self.rise) / (self.len - self.rise).max(1e-4))
        } else {
            1.0
        };
        Some(x * e * self.loud)
    }
}
fn spread(pan: f32) -> [f32; 2] {
    let (r, l) = ((pan.clamp(-1.0, 1.0) + 1.0) * PI * 0.25).sin_cos();
    [l, r]
}

/// The far roar, the breaking front, the hiss of the thin sheet, and the wind.
struct Layer {
    filter: Filter,
    at: usize,
    now: [f32; 2],
    want: [f32; 2],
    /// share of the way to go in 32 samples
    ease: f32,
    pan: [f32; 2],
}
struct Mixer {
    rate: f32,
    noise: Arc<[f32]>,
    layers: [Layer; 4],
    voices: Vec<Voice>,
    n: usize,
    /// how loud the mix has been, and how loud it may be
    level: f32,
    loud: [f32; 2],
}
impl Mixer {
    fn new(rate: f32) -> Mixer {
        let mut dice = Dice(0x5eac0457);
        let mut p = 0.0;
        let noise: Arc<[f32]> = (0..(rate * 3.0) as usize)
            .map(|_| {
                let w = dice.f() * 2.0 - 1.0;
                p = p * 0.97 + w * 0.03;
                w * 0.55 + p * 3.2
            })
            .collect();
        let mut layer = |kind, f, q, v, pan, secs: f32| Layer {
            filter: Filter::new(kind, f, q, rate),
            at: (dice.f() * rate * 2.0) as usize,
            now: [v, f],
            want: [v, f],
            ease: 1.0 - (-32.0 / rate / secs).exp(),
            pan: spread(pan),
        };
        Mixer {
            rate,
            layers: [
                layer(Kind::Low, 240.0, 0.5, 0.16, -0.15, 0.4),
                layer(Kind::Band, 620.0, 0.5, 0.03, 0.15, 0.2),
                layer(Kind::High, 2600.0, 0.4, 0.003, 0.0, 0.25),
                layer(Kind::Band, 420.0, 0.7, 0.012, 0.0, 0.4),
            ],
            noise,
            voices: Vec::with_capacity(64),
            n: 0,
            level: 0.0,
            loud: [0.0, 1.0],
        }
    }
    fn obey(&mut self, o: Order) {
        match o {
            Order::Loud(v) => self.loud[1] = v,
            Order::Sea(v, f) => {
                for (l, v) in self.layers.iter_mut().zip(v) {
                    l.want[0] = v;
                }
                (self.layers[1].want[1], self.layers[2].want[1]) = (f[0], f[1]);
            }
            Order::Voice(v) if self.voices.len() < 48 => self.voices.push(*v),
            Order::Voice(_) => {}
        }
    }
    fn next(&mut self) -> [f32; 2] {
        let mut out = [0.0f32; 2];
        let retune = self.n.is_multiple_of(32);
        for l in &mut self.layers {
            if retune {
                l.now[0] += (l.want[0] - l.now[0]) * l.ease;
                l.now[1] += (l.want[1] - l.now[1]) * l.ease;
                l.filter.tune(l.now[1]);
            }
            let x = l.filter.run(self.noise[(l.at + self.n) % self.noise.len()]) * l.now[0];
            out[0] += x * l.pan[0];
            out[1] += x * l.pan[1];
        }
        self.n += 1;
        let (noise, rate) = (&self.noise, self.rate);
        self.voices.retain_mut(|v| {
            let Some(x) = v.next(noise, rate) else {
                return false;
            };
            let p = spread(v.pan);
            out[0] += x * p[0];
            out[1] += x * p[1];
            true
        });
        // keep the loudest moments in hand: quick to duck, slow to come back
        let peak = out[0].abs().max(out[1].abs());
        let k = if peak > self.level { 0.003 } else { 0.25 };
        self.level += (peak - self.level) * (1.0 - (-1.0 / (rate * k)).exp());
        const FROM: f32 = 0.16;
        let duck = if self.level > FROM {
            (FROM / self.level).powf(0.75)
        } else {
            1.0
        };
        self.loud[0] += (self.loud[1] - self.loud[0]) * (1.0 - (-1.0 / (rate * 0.15)).exp());
        out.map(|x| (x * duck * 1.5 * self.loud[0]).tanh())
    }
}

#[derive(Debug)]
struct Dice(u32);
impl Dice {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1 << 24) as f32
    }
}
/// A handful of grains rubbing: how loud, how long, around which pitch, how far off it, how many, how pure.
struct Rub(f32, f32, f32, f32, u32, f32);
/// A breath of noise that slides from one pitch to another.
struct Breath(f32, f32, f32, f32, f32, Kind);
/// Turns what happened into voices.
struct Maker {
    rate: f32,
    dice: Dice,
    gull: f32,
}
type Out<'a> = &'a mut dyn FnMut(Order);
impl Maker {
    fn new(rate: f32) -> Maker {
        Maker {
            rate,
            dice: Dice(0x0b5e55ed),
            gull: 3.0,
        }
    }
    fn hear(&mut self, all: &[Sound], dt: f32, out: Out<'_>) {
        for s in all {
            self.one(*s, dt, out);
        }
    }
    fn rub(&mut self, r: Rub, out: Out<'_>) {
        let Rub(loud, len, f, off, n, q) = r;
        if loud < 0.004 {
            return;
        }
        let mut own = vec![0.0f32; ((len + 0.05) * self.rate) as usize];
        // the browser counts in samples at 48000 a second
        let k48 = self.rate / 48000.0;
        for _ in 0..n {
            let u = self.dice.f();
            let at = (u * u * len * self.rate) as usize;
            let a = (0.25 + 0.75 * self.dice.f()) * (1.0 - u * 0.7);
            let k = (20.0 + self.dice.f() * 120.0) * k48;
            for (j, s) in own.iter_mut().skip(at).take((k * 6.0) as usize).enumerate() {
                *s += (self.dice.f() * 2.0 - 1.0) * a * (-(j as f32) / k).exp();
            }
        }
        let f = f * (1.0 + off * (self.dice.f() - 0.5));
        out(Order::Voice(Box::new(Voice {
            source: Source::Ready,
            own,
            filter: Some(Filter::new(Kind::Band, f, q * 0.4, self.rate)),
            glide: [(0.0, f); 3],
            sweeps: false,
            loud,
            rise: 0.0,
            left: 0.0,
            len: len + 0.05,
            pan: 0.0,
            n: 0,
        })));
    }
    fn breath(&mut self, b: Breath, out: Out<'_>) {
        let Breath(loud, a, z, len, q, kind) = b;
        if loud < 0.001 {
            return;
        }
        out(Order::Voice(Box::new(Voice {
            source: Source::Noise((self.dice.f() * self.rate) as usize),
            own: vec![],
            filter: Some(Filter::new(kind, a, q, self.rate)),
            glide: [(0.0, a), (len, z.max(30.0)), (len, z.max(30.0))],
            sweeps: true,
            loud,
            rise: 0.008,
            left: 0.0005,
            len,
            pan: 0.0,
            n: 0,
        })));
    }
    fn one(&mut self, s: Sound, dt: f32, out: Out<'_>) {
        use Kind::{Band, Low};
        match s {
            Sound::Step { v, water, wet } => {
                let dry = 1.0 - (wet * 4.0).clamp(0.0, 1.0);
                let sop = ((wet - 0.8) * 5.0).clamp(0.0, 1.0);
                if water > 0.01 {
                    let k = (water * 8.0).clamp(0.3, 1.0);
                    self.breath(Breath(0.30 * v * k, 900.0, 2400.0, 0.22, 0.6, Band), out);
                    return self.rub(Rub(0.16 * v, 0.2, 2600.0, 0.5, 30, 1.0), out);
                }
                if dry > 0.05 {
                    self.breath(Breath(0.16 * v * dry, 2200.0, 1100.0, 0.24, 0.5, Band), out);
                }
                self.breath(
                    Breath(0.34 * v * (1.0 - dry), 190.0, 70.0, 0.09, 0.8, Low),
                    out,
                );
                if sop > 0.05 {
                    self.breath(Breath(0.12 * v * sop, 500.0, 1300.0, 0.12, 3.5, Band), out);
                    self.rub(Rub(0.14 * v * sop, 0.08, 1700.0, 0.4, 14, 2.0), out);
                }
            }
            Sound::Scoop(v, wet) => {
                self.rub(
                    Rub(0.30 * v, 0.28, 1100.0 - 400.0 * wet, 0.4, 150, 1.2),
                    out,
                );
                self.breath(Breath(0.12 * v, 1500.0, 500.0, 0.30, 0.7, Band), out);
                if wet > 0.85 {
                    self.breath(Breath(0.12 * v, 300.0, 900.0, 0.18, 3.0, Band), out);
                }
            }
            Sound::Pat(v) => {
                self.breath(Breath(0.34 * v, 260.0, 90.0, 0.08, 1.0, Low), out);
                self.rub(Rub(0.12 * v, 0.06, 900.0, 0.3, 24, 1.6), out);
            }
            Sound::Splat(v, wet) => {
                self.breath(Breath(0.5 * v, 300.0, 80.0, 0.12, 0.9, Low), out);
                self.rub(
                    Rub(0.35 * v, 0.14, 900.0 + 700.0 * (1.0 - wet), 0.4, 70, 1.3),
                    out,
                );
                if wet > 0.8 {
                    self.breath(Breath(0.2 * v, 700.0, 1500.0, 0.09, 2.5, Band), out);
                }
            }
            Sound::Plop(v) => {
                self.breath(Breath(0.4 * v, 260.0, 900.0, 0.13, 3.5, Band), out);
                self.breath(Breath(0.28 * v, 1400.0, 3200.0, 0.32, 0.5, Band), out);
            }
            Sound::Splash(v) => {
                self.breath(Breath(0.22 * v, 900.0, 2600.0, 0.34, 0.4, Band), out);
                self.rub(Rub(0.14 * v, 0.3, 3000.0, 0.5, 40, 1.0), out);
            }
            Sound::Drip => {
                let f = 420.0 + 200.0 * self.dice.f();
                self.breath(Breath(0.10, f, 160.0, 0.05, 2.5, Band), out);
            }
            Sound::Slump(v) => {
                self.breath(Breath(0.34 * v, 170.0, 60.0, 0.34, 0.7, Low), out);
                self.rub(Rub(0.24 * v, 0.45, 520.0, 0.4, 160, 1.0), out);
            }
            Sound::Crumble => self.rub(Rub(0.08, 0.1, 900.0, 0.5, 24, 2.0), out),
            Sound::Whoosh(v) => self.breath(Breath(0.12 * v, 500.0, 1400.0, 0.2, 0.9, Band), out),
            Sound::Chime(f, loud, at) => out(Order::Voice(Box::new(Voice {
                source: Source::Sine(0.0),
                own: vec![],
                filter: None,
                glide: [(0.0, f); 3],
                sweeps: false,
                loud,
                rise: 0.008,
                left: 0.0004,
                len: 0.7,
                pan: 0.0,
                n: -((at * self.rate) as i64),
            }))),
            Sound::Sea(near, brk, run) => {
                let r = (run * 0.7).clamp(0.0, 1.0);
                out(Order::Sea(
                    [
                        0.10 + 0.07 * near + 0.08 * brk,
                        0.015 + 0.16 * brk * (0.35 + 0.65 * near),
                        0.002 + 0.040 * near * r + 0.010 * brk * near,
                        0.012,
                    ],
                    [420.0 + 620.0 * brk, 2300.0 + 2600.0 * run.clamp(0.0, 1.0)],
                ));
                self.gull -= dt;
                if self.gull < 0.0 {
                    self.gull = 6.0 + self.dice.f() * 13.0;
                    self.call(out);
                }
            }
        }
    }
    /// A gull, one to four cries.
    fn call(&mut self, out: Out<'_>) {
        let loud = 0.028 + 0.03 * self.dice.f();
        let pan = self.dice.f() * 1.6 - 0.8;
        let mut at = 0.0;
        for _ in 0..1 + (self.dice.f() * 4.0) as u32 {
            let f = 980.0 + self.dice.f() * 220.0;
            let len = 0.24 + 0.2 * self.dice.f();
            out(Order::Voice(Box::new(Voice {
                source: Source::Saw(0.0),
                own: vec![],
                filter: Some(Filter::new(Kind::Band, 1900.0, 1.2, self.rate)),
                glide: [(0.0, f), (len * 0.3, f * 1.55), (len, f * 0.8)],
                sweeps: false,
                loud,
                rise: 0.03,
                left: 0.0004,
                len,
                pan,
                n: -((at * self.rate) as i64),
            })));
            at += len + 0.06 + self.dice.f() * 0.12;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// `secs` of a beach on which `all` happens at the start.
    fn play(all: &[Sound], secs: f32) -> Vec<[f32; 2]> {
        let rate = 48000.0;
        let (mut m, mut k) = (Mixer::new(rate), Maker::new(rate));
        k.gull = 1e9;
        let mut orders = vec![];
        k.hear(all, 0.0, &mut |o| orders.push(o));
        for o in orders {
            m.obey(o);
        }
        (0..(secs * rate) as usize).map(|_| m.next()).collect()
    }
    fn loudness(a: &[[f32; 2]]) -> f32 {
        (a.iter().map(|s| s[0] * s[0] + s[1] * s[1]).sum::<f32>() / (2 * a.len()) as f32).sqrt()
    }
    #[test]
    fn every_sound_is_heard_and_none_clips() {
        let calm = Sound::Sea(0.0, 0.0, 0.0);
        let sounds = [
            Sound::Step {
                v: 1.0,
                water: 0.0,
                wet: 0.0,
            },
            Sound::Step {
                v: 1.0,
                water: 0.0,
                wet: 1.0,
            },
            Sound::Step {
                v: 1.0,
                water: 0.1,
                wet: 1.0,
            },
            Sound::Scoop(1.0, 0.6),
            Sound::Pat(1.0),
            Sound::Splat(1.0, 0.9),
            Sound::Plop(1.0),
            Sound::Splash(1.0),
            Sound::Slump(1.0),
            Sound::Whoosh(1.0),
            Sound::Chime(880.0, 0.16, 0.0),
        ];
        // the surf alone, once it has settled
        let sea = play(&[calm], 1.0);
        for s in sounds {
            let a = play(&[calm, s], 1.0);
            let own: Vec<_> = a
                .iter()
                .zip(&sea)
                .map(|(a, b)| [a[0] - b[0], a[1] - b[1]])
                .collect();
            assert!(loudness(&own[..14400]) > 0.0006, "{s:?} cannot be heard");
            assert!(
                a.iter().flatten().all(|x| x.is_finite() && x.abs() < 0.95),
                "{s:?} is too loud"
            );
        }
    }
    #[test]
    fn a_wave_that_breaks_is_louder_and_then_dies_down() {
        let quiet = loudness(&play(&[Sound::Sea(0.2, 0.0, 0.0)], 2.0)[48000..]);
        let loud = loudness(&play(&[Sound::Sea(1.0, 1.0, 1.0)], 2.0)[48000..]);
        assert!(loud > quiet * 1.3 && loud < 0.5, "{quiet} {loud}");
    }
    #[test]
    fn all_at_once_stays_in_hand() {
        let all = [Sound::Slump(1.2), Sound::Splat(1.2, 1.0), Sound::Plop(1.0)].repeat(12);
        let a = play(&all, 1.5);
        assert!(a.iter().flatten().all(|x| x.abs() <= 1.0));
        let tail = &a[60000..];
        assert!(loudness(tail) < 0.3);
    }
}

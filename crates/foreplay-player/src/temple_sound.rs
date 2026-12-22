// SPDX-License-Identifier: MPL-2.0
//! Streaming stereo counterpart of temple_gpu/shade.wgsl::soundtrack.
//! Keep the hydrated footstep clock at 48 kHz, then resample the complete mix.
use bevy_math::Vec3;
use foreplay_audio::CpalAudioDriver;
use foreplay_player::hydration::TempleWalk;
use foreplay_render::{temple_dispatch::TEMPLE_SEED, temple_gpu::pack_banks};

const RATE: u32 = 48_000;
const FRAMES: usize = 400;

const ACCENT: f64 = 0.24;

// The fixed-end rails in temple_gpu/pack.rs::rail_mode start at zero
// displacement. A strike changes velocity without interrupting an earlier
// vibration. The two quadratures advance by one exact damped rotation per
// sample. There is no per-hit voice allocation or global phase reset.
#[derive(Debug)]
struct Rail {
    displacement: f64,
    quadrature: f64,
    cos: f64,
    sin: f64,
    impulse: f64,
}
impl Rail {
    fn new(omega: f64, decay: f64, gain: f64) -> Self {
        let dt = 1. / f64::from(RATE);
        let (s, c) = (omega * dt).sin_cos();
        let attenuation = (-decay * dt).exp();
        Self {
            displacement: 0.,
            quadrature: 0.,
            cos: c * attenuation,
            sin: s * attenuation,
            impulse: gain * ACCENT,
        }
    }

    fn reset(&mut self) {
        self.displacement = 0.;
        self.quadrature = 0.;
    }

    fn start_block(&mut self, hit: bool) {
        // Discard inaudible tails before they reach denormal magnitudes.
        if self.displacement.abs() + self.quadrature.abs() < 1e-16 {
            self.reset();
        }
        if hit {
            self.quadrature += self.impulse;
        }
    }

    fn sample(&mut self) -> f64 {
        let x = self.displacement;
        self.displacement = x * self.cos + self.quadrature * self.sin;
        self.quadrature = self.quadrature * self.cos - x * self.sin;
        x
    }
}

#[derive(Debug)]
struct ContactMode {
    a: Rail,
    b: Rail,
    pan: f32,
}

impl ContactMode {
    fn new(bank: &[f32; 512], slot: usize) -> Self {
        // Packed voices interleave stone, timber and surf. There are
        // eleven modes per solid material, with two rails per mode.
        let voice = slot / 2 * 3 + slot % 2;
        let param = |k: usize| f64::from(bank[128 + 8 * voice + k]);
        let gain = param(3);
        let split = param(7);
        Self {
            a: Rail::new(param(0), param(2), gain * (1. - split)),
            b: Rail::new(param(0) * param(5), param(2), gain * split),
            pan: if voice % 2 == 0 { -0.32 } else { 0.32 },
        }
    }
}

#[derive(Debug)]
pub(crate) struct TempleSound {
    // Bank 5 has 128 motion words, 32 eight-word voices and 64 two-word notes.
    bank: [f32; 512],
    surf: [f32; 10],
    contacts: [ContactMode; 22],
    drive: f32,
    steps: [u64; 2],
    position: Option<Vec3>,
    last_tick: Option<u64>,
    rate: u32,
    remainder: u32,
    previous: [f32; 2],
    fade: f32,
    frames: Vec<[f32; 2]>,
}

impl TempleSound {
    pub(crate) fn new() -> Self {
        let packed = pack_banks(TEMPLE_SEED);
        let bank = std::array::from_fn(|i| f32::from_bits(packed[7680 + i]));
        Self {
            contacts: std::array::from_fn(|slot| ContactMode::new(&bank, slot)),
            bank,
            surf: [0.; 10],
            drive: 0.0,
            steps: [0; 2],
            position: None,
            last_tick: None,
            rate: 0,
            remainder: 0,
            previous: [0.0; 2],
            fade: 0.0,
            frames: Vec::with_capacity(1600),
        }
    }

    pub(crate) fn push(&mut self, driver: &CpalAudioDriver, walk: &TempleWalk, tick: u64) {
        let rate = driver.sample_rate();
        let ring = driver.ring_buffer();
        let max_frames = rate.div_ceil(120) as usize;
        if rate == 0 || max_frames > ring.capacity() || self.last_tick == Some(tick) {
            return;
        }

        // Up to six ticks of latency. Only the hardware callback owns the live read end.
        let limit = (max_frames * 6).min(ring.capacity());
        if driver.is_virtual() {
            while ring.available_read() > limit - max_frames {
                let _ = ring.pop();
            }
        } else if ring.available_read() > limit - max_frames {
            // Discard a catch-up tick instead of accumulating stale footfalls.
            self.fade = 0.0;
            return;
        } else if ring.is_empty() {
            // A short silent lead protects the first device callback during a redraw.
            self.fade = 0.0;
            for _ in 0..(max_frames * 3).min(limit - max_frames) {
                let _ = ring.push([0.0; 2]);
            }
        }

        if self.rate != rate || self.last_tick.and_then(|t| t.checked_add(1)) != Some(tick) {
            self.fade = 0.0;
            self.remainder = 0;
            self.previous = [0.0; 2];
            self.surf.fill(0.);
            self.reset_contacts();
            self.rate = rate;
        }
        self.last_tick = Some(tick);
        let moving = self
            .position
            .is_some_and(|p| p.distance_squared(walk.position) > 1e-9);
        self.position = Some(walk.position);
        let steps = [walk.stone_steps, walk.wood_steps];
        let hits = [steps[0] > self.steps[0], steps[1] > self.steps[1]];
        self.steps = steps;

        self.render(&walk.audio_block, tick.saturating_sub(1), moving, hits);
        let written = driver.push_frames(&self.frames);
        debug_assert_eq!(written, self.frames.len());
    }

    fn reset_contacts(&mut self) {
        for mode in &mut self.contacts {
            mode.a.reset();
            mode.b.reset();
        }
    }

    fn render(&mut self, block: &[f32; FRAMES], tick: u64, moving: bool, hits: [bool; 2]) {
        self.frames.clear();
        let start = tick as f64 / 120.0;
        let prev = self.surf;
        for (slot, gain) in self.surf.iter_mut().enumerate() {
            let j = 3 * slot + 2;
            let i = 128 + 8 * j;
            let wave = (1.1 * (start + 1. / 120.) + j as f64).sin() as f32;
            *gain = self.bank[i + 3] * (self.bank[i + 4] + self.bank[i + 6] * wave);
        }
        for (slot, mode) in self.contacts.iter_mut().enumerate() {
            let hit = hits[slot % 2];
            mode.a.start_block(hit);
            mode.b.start_block(hit);
        }

        for (sample, &impact) in block.iter().enumerate() {
            let t = start + sample as f64 / f64::from(RATE);
            let u = (sample + 1) as f32 / FRAMES as f32;
            let mut mixed = [if impact.is_finite() {
                0.42 * impact
            } else {
                0.0
            }; 2];
            for mode in &mut self.contacts {
                let signal = (mode.a.sample() + mode.b.sample()) as f32;
                mixed[0] += signal * (1. - mode.pan);
                mixed[1] += signal * (1. + mode.pan);
            }
            for (slot, &gain) in prev.iter().enumerate() {
                let j = slot * 3 + 2;
                let level = gain + (self.surf[slot] - gain) * u;
                if level.abs() < 1e-7 {
                    continue;
                }
                let i = 128 + 8 * j;
                let phase = f64::from(self.bank[i]) * t + f64::from(self.bank[i + 1]);
                let primary = phase.sin() as f32;
                let split = (phase * f64::from(self.bank[i + 5])).sin() as f32;
                let signal = level * (primary + (split - primary) * self.bank[i + 7]);
                let pan = if j % 2 == 0 { -0.32 } else { 0.32 };
                mixed[0] += signal * (1.0 - pan);
                mixed[1] += signal * (1.0 + pan);
            }

            let clock = t * 3.0;
            let note = (clock.floor() as usize & 15) * 2;
            let beat = clock.fract() as f32;
            let env = (1.0 - (-34.0 * beat).exp()) * (1.0 - beat).powi(2);
            self.drive += (if moving { 1.0 } else { 0.0 } - self.drive) * 0.0005;
            for track in 0..4 {
                let i = 384 + track * 32 + note;
                let tone = self.bank[i + 1] * (self.bank[i] * beat / 3.0).sin();
                let signal = tone * env * (0.76 + 0.24 * self.drive) * 0.52;
                let pan = (track as f32 - 1.5) * 0.16;
                mixed[0] += signal * (1.0 - pan);
                mixed[1] += signal * (1.0 + pan);
            }
            self.fade = (self.fade + 1.0 / 960.0).min(1.0);
            self.resample(mixed.map(|s| (s * self.fade).clamp(-0.9, 0.9)));
        }
    }

    // Preserve the fractional output clock and interpolation history across 400-frame
    // boundaries. At 44.1 kHz this emits alternating 367/368 frame blocks.
    fn resample(&mut self, current: [f32; 2]) {
        self.remainder += self.rate;
        while self.remainder >= RATE {
            self.remainder -= RATE;
            let fraction = self.remainder as f32 / self.rate as f32;
            self.frames.push(std::array::from_fn(|ch| {
                current[ch] + (self.previous[ch] - current[ch]) * fraction
            }));
        }
        self.previous = current;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::HydratedGameSession;

    // Direct impulse response with a local clock per strike. This does not
    // use the mixer recurrence. Average the two channels to undo panning.
    fn impulse(bank: &[f32; 512], material: usize, age: usize) -> f64 {
        let t = age as f64 / f64::from(RATE);
        (material..32)
            .step_by(3)
            .map(|j| {
                let term = |k: usize| f64::from(bank[128 + 8 * j + k]);
                let phase = term(0) * t;
                let beat = (1. - term(7)) * phase.sin() + term(7) * (phase * term(5)).sin();
                ACCENT * term(3) * beat * (-term(2) * t).exp()
            })
            .sum()
    }

    fn check_contacts(label: &str, events: [(usize, usize); 3]) {
        let mut wet = TempleSound::new();
        let mut bed = TempleSound::new();
        let mut broken = TempleSound::new();
        for sound in [&mut wet, &mut bed, &mut broken] {
            sound.rate = RATE;
            sound.fade = 1.;
        }
        let capacity = wet.frames.capacity();
        let mut peak = 0_f64;
        let mut seam = 0_f64;
        let mut error = 0_f64;
        let mut previous = 0_f64;
        let mut prev_broken = 0_f64;
        let mut lost_tail = 0_f64;
        for tick in 0..events[2].0 + 5 {
            let hits = std::array::from_fn(|material| events.contains(&(tick, material)));
            // Negative control: deliberately silence all ringing modes on every new strike.
            if hits.contains(&true) {
                broken.reset_contacts();
            }
            broken.render(&[0.; FRAMES], tick as u64, true, hits);
            wet.render(&[0.; FRAMES], tick as u64, true, hits);
            bed.render(&[0.; FRAMES], tick as u64, true, [false; 2]);
            assert_eq!(wet.frames.capacity(), capacity);
            assert_eq!(wet.frames.len(), FRAMES);
            for (i, ([a, b], [c, d])) in wet.frames.iter().zip(&bed.frames).enumerate() {
                let actual = 0.5 * (f64::from(a - c) + f64::from(b - d));
                let mut expected = 0.;
                for &(start, material) in &events {
                    if start <= tick {
                        expected += impulse(&wet.bank, material, (tick - start) * FRAMES + i);
                    }
                }
                peak = peak.max(actual.abs());
                let residual = actual - expected;
                let [l, r] = broken.frames[i];
                let interrupted = 0.5 * (f64::from(l - c) + f64::from(r - d)) - expected;
                error = error.max(residual.abs());
                if i == 0 {
                    seam = seam.max((residual - previous).abs());
                    if tick == events[1].0 || tick == events[2].0 {
                        lost_tail = lost_tail.max((interrupted - prev_broken).abs());
                    }
                }
                prev_broken = interrupted;
                previous = residual;
            }
        }
        println!(
            "{label}: peak {peak:.6}, max sample error {error:.2e}, block seam error {seam:.2e}, discarded-tail seam {lost_tail:.6}"
        );
        assert!(peak > 0.005 && error < 1e-6 && seam < 1e-6);
        assert!(
            lost_tail > 0.0002,
            "{label} negative control missed the reset"
        );
    }

    #[test]
    fn repeated_strikes_add_velocity_without_cutting_the_previous_tail() {
        check_contacts("stone repeats", [(5, 0), (17, 0), (65, 0)]);
        check_contacts("wood repeats", [(5, 1), (17, 1), (65, 1)]);
    }

    #[test]
    fn changing_surface_keeps_both_responses_in_the_mix() {
        check_contacts("stone-wood-stone", [(5, 0), (17, 1), (29, 0)]);
        check_contacts("wood-stone-wood", [(5, 1), (17, 0), (29, 1)]);
    }

    #[test]
    fn resampling_preserves_pitch_and_boundaries() {
        for rate in [44_100, 48_000, 96_000] {
            let mut sound = TempleSound::new();
            sound.rate = rate;
            let mut crossings: i32 = 0;
            let mut last = 0.0_f32;
            let mut count = 0;
            for tick in 0..120 {
                sound.frames.clear();
                for i in 0..FRAMES {
                    let t = (tick * FRAMES + i) as f64 / f64::from(RATE);
                    let wave = (t * 440.0 * std::f64::consts::TAU).sin() as f32;
                    sound.resample([wave; 2]);
                }
                count += sound.frames.len();
                for &[v, _] in &sound.frames {
                    assert!((v - last).abs() < 0.064);
                    crossings += i32::from(last <= 0.0 && v > 0.0);
                    last = v;
                }
            }
            assert_eq!(count, rate as usize);
            assert_eq!(crossings, 440);
        }
    }

    #[test]
    fn ambient_mix_is_stereo_continuous_and_motion_sensitive() {
        let mut idle = TempleSound::new();
        let mut moving = TempleSound::new();
        let mut last = 0.0_f32;
        let mut peak = 0.0_f32;
        let mut width = 0.0_f32;
        for tick in 0..45 {
            for (sound, active) in [(&mut idle, false), (&mut moving, true)] {
                sound.rate = RATE;
                sound.render(&[0.0; FRAMES], tick, active, [false; 2]);
            }
            for &[left, right] in &idle.frames {
                assert!(left.is_finite() && right.is_finite());
                assert!((left - last).abs() < 0.012);
                last = left;
                peak = peak.max(left.abs()).max(right.abs());
                width += (left - right).abs();
            }
        }
        assert!(width > 1.0 && (0.005..0.2).contains(&peak));
        assert_ne!(moving.frames, idle.frames);
    }

    #[test]
    fn virtual_queue_tracks_cadence_and_stays_bounded() {
        let scene =
            include_str!("../../../templates/coastal-temple-island/coastal_temple_island.fscn");
        let mut session = HydratedGameSession::from_fscn_str(scene).unwrap();
        let driver = CpalAudioDriver::new_virtual(44_100);
        let mut sound = TempleSound::new();
        let mut peak = 0.0_f32;
        for tick in 1..=60 {
            session.step_120hz();
            let walk = session.temple_walk.as_ref().unwrap();
            sound.push(&driver, walk, tick);
            sound.push(&driver, walk, tick);
            let n = driver.ring_buffer().available_read();
            if tick <= 40 {
                assert_eq!(n, if tick % 2 == 1 { 367 } else { 368 });
                for pair in driver.pump_virtual(n) {
                    for v in pair {
                        assert!(v.is_finite());
                        peak = peak.max(v.abs());
                    }
                }
            } else {
                assert!(n <= 6 * 368);
            }
        }
        assert!(peak > 0.06 && peak <= 0.9);
    }
}

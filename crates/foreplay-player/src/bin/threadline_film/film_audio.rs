// SPDX-License-Identifier: MPL-2.0
//! Offline, route-clocked Foley. All cameras and cuts share the same mix.
//! Render the route from its start so a window has identical filter state.

use super::{
    Route, camera,
    world::{self, World},
};
use bevy_math::Vec3;
use foreplay_audio::{ProceduralAtmosphereFoley, SAMPLE_RATE, encode_pcm_wav_i16};
use foreplay_core::seed_tree_pcg::SeedTreeRng;
use std::{f32::consts::TAU, fs, path::Path};

const RATE: usize = SAMPLE_RATE as usize;
const BLOCK: usize = RATE / 60;
type Stereo = [f32; 2];

pub fn write_wave(path: &Path, routes: &[Route], from: f64, until: f64) -> Result<(), String> {
    let duration = routes.iter().map(|r| f64::from(r.seconds())).sum::<f64>();
    if !(0.0..duration).contains(&from) || !(from..=duration).contains(&until) {
        return Err("Sound window outside the film".into());
    }
    let first = (from * RATE as f64).round() as usize;
    let end = (until * RATE as f64).round() as usize;
    if end <= first {
        return Err("Empty sound window".into());
    }
    let mut mix = vec![[0.; 2]; end - first];
    let mut start = 0;
    for &route in routes {
        let stop = start + route.seconds() as usize * RATE;
        let a = start.max(first);
        let b = stop.min(end);
        if a < b {
            render_route(route, a - start, &mut mix[a - first..b - first]);
        }
        start = stop;
    }
    fs::write(path, encode_pcm_wav_i16(&mix, SAMPLE_RATE))
        .map_err(|err| format!("{}: {err}", path.display()))
}

// Independent contact patches. A slow rumble, a grit band and sparse
// decaying crackles share one seeded source per tire.
#[derive(Default)]
pub(super) struct Tire {
    low: f32,
    mid: f32,
    grit: f32,
}

impl Tire {
    pub(super) fn sample(&mut self, noise: f32, speed: f32, wood: bool) -> f32 {
        self.low += 0.024 * (noise - self.low);
        self.mid += 0.22 * (noise - self.mid);
        self.grit *= 0.989;
        if noise > 1. - 0.0007 * speed {
            self.grit = 1.;
        }
        let surface = if wood {
            0.012
        } else {
            0.046 + self.grit * 0.31
        };
        (0.32 * self.low + (self.mid - self.low) * surface) * (speed * 0.14).sqrt()
    }
}

fn render_route(route: Route, first: usize, mix: &mut [Stereo]) {
    let world = World::new(route);
    let (roots, deck) = world::audio_surface(route);
    let wet = route == Route::Ravine;
    let falls = if wet {
        let p = world.sample(560.);
        p.position + p.tangent.cross(Vec3::Y).normalize() * 4.55
    } else {
        Vec3::ZERO
    };
    let mut weather = ProceduralAtmosphereFoley::new(RATE as f32);
    let mut rng = SeedTreeRng::from_seed(0x4827 + route.length() as u64);
    let mut tires = [Tire::default(), Tire::default()];
    let mut wash = [0.; 2];
    let mut wheel = camera::wheel_stations(&world, 0.);
    let mut s = 0.;
    for frame in 0..(first + mix.len()).div_ceil(BLOCK) {
        let start = frame * BLOCK;
        let next = camera::station_at(route, (frame + 1) as f32 / 60.);
        let speed = ((next - s) * 60.).max(0.);
        let end = camera::wheel_stations(&world, next);
        let mut on_wood = [false; 2];
        for i in 0..2 {
            let (a, b) = (wheel[i], end[i]);
            let mut hit = |at: f32, strength: f32, frequency: f32| {
                if a < at && at <= b {
                    let offset = ((at - a) / (b - a) * BLOCK as f32).round() as usize;
                    knock(
                        mix,
                        (start + offset) as isize - first as isize,
                        i,
                        strength,
                        frequency,
                    );
                }
            };
            for &(root, height, _) in roots {
                hit(root, height * 1.65, 84. + 170. * height);
            }
            if let Some((entrance, len)) = deck {
                on_wood[i] = (entrance..entrance + len).contains(&a);
                if b >= entrance && a <= entrance + len {
                    let boards = (len / 0.17).round() as usize;
                    for board in 0..=boards {
                        hit(
                            entrance + board as f32 * len / boards as f32,
                            0.095,
                            156. + (board * 13 % 31) as f32,
                        );
                    }
                }
            }
        }

        let mut water = [0.; 2];
        let mut splash = 0.;
        if wet {
            let p = world.sample(s);
            let delta = falls - p.position;
            let pan = delta
                .normalize_or_zero()
                .dot(p.tangent.cross(Vec3::Y).normalize());
            let cascade = 0.27 / (1. + delta.length_squared() / 77.);
            let creek = 0.105 / (1. + ((s - 390.) / 5.).powi(2));
            for axle in wheel {
                splash += (1. - (axle - 390.).abs() / 0.94).max(0.);
            }
            water = [1. - 0.55 * pan, 1. + 0.55 * pan]
                .map(|side| cascade * side + creek + 0.18 * splash);
        }
        weather.set_parameters(
            (water[0] + water[1] + splash).min(1.),
            1.7 + 2. * speed,
            0.,
            0.,
        );
        for j in 0..BLOCK {
            let wind = weather.process_sample() * 1.15;
            let front = tires[0].sample(rng.range_f32(-1., 1.), speed, on_wood[0]);
            let rear = tires[1].sample(rng.range_f32(-1., 1.), speed, on_wood[1]);
            let mut sound = [front + rear * 0.68, rear + front * 0.68];
            for side in 0..2 {
                wash[side] += 0.315 * (rng.range_f32(-1., 1.) - wash[side]);
                sound[side] += wind + wash[side] * water[side];
            }
            let index = start + j;
            if index >= first && index < first + mix.len() {
                let sample = &mut mix[index - first];
                let remaining = route.seconds() as usize * RATE - index - 1;
                let fade = (index.min(remaining) as f32 / 2400.).min(1.);
                for side in 0..2 {
                    sample[side] = ((sample[side] + sound[side]) * 1.65).tanh() * fade;
                }
            }
        }
        s = next;
        wheel = end;
    }
}

// Two damped modes, with a lower and slightly quieter rear tire response.
fn knock(mix: &mut [Stereo], start: isize, axle: usize, gain: f32, hz: f32) {
    let frequency = hz * if axle == 0 { 1. } else { 0.81 };
    for i in 0..RATE / 8 {
        let Some(sample) = mix.get_mut((start + i as isize) as usize) else {
            continue;
        };
        let t = i as f32 / RATE as f32;
        let phase = TAU * frequency * t;
        let low = phase.sin() * (-44. * t).exp();
        let click = (phase * 4.37).sin() * (-132. * t).exp();
        let thud = gain * (low + 0.46 * click);
        sample[axle] += thud;
        sample[1 - axle] += thud * 0.79;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_partial_take_keeps_the_full_ride_sound() {
        // Hemlock's first root passes between the wheels inside this window.
        let first = RATE * 3 + 113;
        let mut full = vec![[0.; 2]; 5 * RATE];
        render_route(Route::Hemlock, 0, &mut full);
        let mut clip = vec![[0.; 2]; RATE + 437];
        render_route(Route::Hemlock, first, &mut clip);
        assert!(clip == full[first..first + clip.len()]);
        assert!(clip.iter().any(|[l, r]| (l - r).abs() > 0.01));
        assert!(clip.iter().flatten().all(|v| v.abs() < 1.));
    }
}

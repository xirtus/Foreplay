// SPDX-License-Identifier: MPL-2.0
//! A repeatable coastal squall and bounded, world-space weather geometry.

use bevy_math::Vec3;

use super::types::{CameraFrame, SURF_COVE_POS, TranslucentVertex};

const HZ: f32 = 60.0;
const RAIN_KIND: u32 = 13;
const MIST_KIND: u32 = 6;
const RAIN_CANDIDATES: u32 = 896;
const MAX_RAIN: usize = 312;
const MAX_MIST: u32 = 28;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct WeatherSample {
    pub wind: Vec3,
    pub rain: f32,
    pub flash: f32,
    pub mist: f32,
    time_s: f32,
    advection: f32,
}

/// One source for animation, weather lighting, and contact wetting. Time
/// advances with the shore simulation, including while rebuilding a replay.
pub(super) fn sample(tick: u32) -> WeatherSample {
    let time_s = tick as f32 / HZ;
    let arrive = ramp(16.6, 19.1, time_s);
    let leave = ramp(23.0, 26.0, time_s);
    let storm = arrive * (1.0 - leave);
    let gust = (time_s * 2.35 - 0.6).sin();
    let rain = storm * (0.89 + 0.11 * (time_s * 1.42).sin());
    let mist = ramp(18.6, 21.3, time_s) * (1.0 - ramp(25.0, 31.8, time_s)) * 0.67;
    let flash = flash_at(time_s, 19.46, 0.73)
        .max(flash_at(time_s, 19.69, 0.31))
        .max(flash_at(time_s, 22.41, 0.52));
    // Integrate the ease-in and ease-out so the particle field does not shift
    // abruptly when a rain level changes. The smaller gust swings trail it.
    let advection = 0.70 * time_s
        + 5.4 * (integral_ramp(16.6, 19.1, time_s) - integral_ramp(23.0, 26.0, time_s))
        + 0.29 * storm * (time_s * 2.35 - 0.6).cos();
    WeatherSample {
        wind: Vec3::new(
            0.70 + storm * (5.4 - 0.68 * gust),
            storm * 0.29,
            storm * -1.65,
        ),
        rain,
        flash,
        mist,
        time_s,
        advection,
    }
}

/// Draw transient quads from analytically advected, stable world seeds. Camera
/// motion only culls and turns the quads. It never respawns the weather field.
pub(super) fn append(
    weather: WeatherSample,
    camera: &CameraFrame,
    vertices: &mut Vec<TranslucentVertex>,
    indices: &mut Vec<u32>,
) {
    if camera.underwater || weather.rain.max(weather.mist) < 0.006 {
        return;
    }
    let forward = (camera.target - camera.eye).normalize_or(Vec3::NEG_Z);
    let up = camera.up.normalize_or(Vec3::Y);
    let right = forward.cross(up).normalize_or(Vec3::X);
    let up = right.cross(forward).normalize_or(Vec3::Y);

    if weather.mist > 0.006 {
        for id in (0..MAX_MIST).rev() {
            let row = (id / 7) as f32;
            let jitter = unit_hash(id ^ 0xe41d_3b25);
            let t = (unit_hash(id) + weather.advection * 0.0069).fract();
            let x = -25.0 + 50.0 * t;
            let z = 0.65 - row * 4.4 + 1.8 * (jitter - 0.5);
            let y = 0.25
                + 0.36 * row
                + (0.15 + 0.21 * jitter) * (weather.time_s * 0.63 + x * 0.17).sin();
            let center = SURF_COVE_POS + Vec3::new(x, y, z);
            let range = center.distance(camera.eye);
            let face = (camera.eye - center).normalize_or(-forward);
            let edge = ramp(0.02, 0.16, t) * (1.0 - ramp(0.84, 0.98, t));
            let pulses = 0.49 + 0.51 * (weather.time_s * 1.13 + x * 0.23 + z * 0.61).sin().abs();
            let alpha = weather.mist * edge * pulses * ramp(1.2, 4.0, range) * 0.29;
            if alpha < 0.008 || forward.dot(center - camera.eye) < -2.1 {
                continue;
            }
            let half_width = 0.9 + 1.28 * jitter;
            push_quad(
                center,
                right * half_width,
                up * (0.28 + 0.21 * jitter),
                face,
                MIST_KIND,
                alpha,
                vertices,
                indices,
            );
        }
    }

    if weather.rain < 0.006 {
        return;
    }
    let mut accepted = 0;
    for id in 0..RAIN_CANDIDATES {
        let seed = id.wrapping_mul(0x14f2_c45d) ^ 0x1dfa_74d1;
        let threshold = unit_hash(seed ^ 0x4af3_f2b1);
        let fall = 8.9 + 5.1 * unit_hash(seed ^ 0xfca3_6cc5);
        let x = (unit_hash(seed) + weather.advection / 61.0).fract();
        let z = (unit_hash(seed ^ 0x8ed9_8d64) - 0.025 * weather.advection).rem_euclid(1.0);
        let height = (unit_hash(seed ^ 0x3c10_53ca) - weather.time_s * fall / 13.6).rem_euclid(1.0);
        let center =
            SURF_COVE_POS + Vec3::new(-30.0 + 61.0 * x, 0.06 + 13.6 * height, -40.0 + 59.0 * z);
        let toward = center - camera.eye;
        let range = toward.length();
        let down_screen = forward.dot(toward);
        if !(0.38..=40.0).contains(&range) || down_screen <= 0.15 || down_screen < range * 0.49 {
            continue;
        }
        let wet = ramp(threshold * 0.82, threshold * 0.82 + 0.20, weather.rain);
        let edge = ramp(0.10, 1.04, 13.6 * height.min(1.0 - height))
            * ramp(0.005, 0.07, x.min(1.0 - x))
            * ramp(0.005, 0.07, z.min(1.0 - z));
        let range_fade = ramp(0.38, 1.7, range) * (1.0 - ramp(21.0, 39.0, range));
        let alpha = (0.19 + 0.34 * weather.rain) * wet * edge * range_fade;
        if alpha < 0.012 {
            continue;
        }
        let face = -toward / range;
        let streak = Vec3::new(-weather.wind.x, fall - weather.wind.y, -weather.wind.z).normalize();
        let side = streak.cross(face).normalize_or(right);
        let thickness = (0.011 + 0.009 * threshold) * (1.0 + 0.023 * range);
        let stretch = (0.125 + 0.117 * threshold) * (1.0 + 0.21 * weather.rain);
        push_quad(
            center,
            side * thickness,
            streak * stretch,
            face,
            RAIN_KIND,
            alpha,
            vertices,
            indices,
        );
        accepted += 1;
        if accepted == MAX_RAIN {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_quad(
    center: Vec3,
    right: Vec3,
    up: Vec3,
    face: Vec3,
    kind: u32,
    alpha: f32,
    vertices: &mut Vec<TranslucentVertex>,
    indices: &mut Vec<u32>,
) {
    let base = vertices.len() as u32;
    for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
        let pos = center + (u * 2.0 - 1.0) * right + (v * 2.0 - 1.0) * up;
        vertices.push(TranslucentVertex {
            position: pos.to_array(),
            kind,
            normal: face.to_array(),
            foam: alpha,
            uv: [u, v],
        });
    }
    indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn ramp(start: f32, end: f32, time: f32) -> f32 {
    let t = ((time - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn integral_ramp(start: f32, end: f32, time: f32) -> f32 {
    let duration = end - start;
    let u = ((time - start) / duration).clamp(0.0, 1.0);
    duration * u * u * u * (1.0 - 0.5 * u) + (time - end).max(0.0)
}

fn flash_at(time: f32, at: f32, peak: f32) -> f32 {
    peak * ramp(at - 0.045, at, time) * (1.0 - ramp(at, at + 0.23, time))
}

fn unit_hash(mut value: u32) -> f32 {
    value = (value ^ (value >> 16)).wrapping_mul(0x7feb_352d);
    value = (value ^ (value >> 15)).wrapping_mul(0x846c_a68b);
    ((value ^ (value >> 16)) >> 8) as f32 * (1.0 / 16_777_216.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squall_preserves_the_opening_and_leaves_trailing_mist() {
        let clear = sample(14 * 60);
        assert_eq!(clear.wind, Vec3::X * 0.70);
        assert_eq!((clear.rain, clear.flash, clear.mist), (0.0, 0.0, 0.0));
        let storm = sample(20 * 60);
        assert!(storm.rain > 0.75 && storm.wind.x > 5.0);
        assert!(sample(1168).flash > 0.5);
        let trailing = sample(27 * 60);
        assert_eq!(trailing.rain, 0.0);
        assert!(trailing.mist > 0.3);
        let cleared = sample(34 * 60);
        assert_eq!((cleared.rain, cleared.flash, cleared.mist), (0.0, 0.0, 0.0));
    }

    #[test]
    fn weather_geometry_is_repeatable_and_bounded() {
        let camera = CameraFrame {
            eye: SURF_COVE_POS + Vec3::new(0.35, 2.32, 5.6),
            target: SURF_COVE_POS + Vec3::new(0.5, -0.78, -7.4),
            up: Vec3::Y,
            fov_deg: 54.0,
            near: 0.08,
            far: 1000.0,
            underwater: false,
            inside_tunnel: false,
            inside_bunker: false,
        };
        let collect = |tick| {
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            append(sample(tick), &camera, &mut vertices, &mut indices);
            (vertices, indices)
        };
        assert!(collect(840).0.is_empty());
        let (vertices, indices) = collect(1290);
        let (replay_vertices, replay_indices) = collect(1290);
        assert_eq!(indices, replay_indices);
        assert_eq!(vertices.len(), replay_vertices.len());
        assert!(vertices.iter().zip(replay_vertices).all(|(a, b)| {
            a.position == b.position
                && a.kind == b.kind
                && a.foam == b.foam
                && a.position.iter().all(|value| value.is_finite())
        }));
        assert!(vertices.iter().any(|v| v.kind == RAIN_KIND));
        assert!(vertices.iter().any(|v| v.kind == MIST_KIND));
        assert!(vertices.len() <= 4 * (MAX_RAIN + MAX_MIST as usize));
        assert!(indices.iter().all(|&index| index < vertices.len() as u32));
    }
}

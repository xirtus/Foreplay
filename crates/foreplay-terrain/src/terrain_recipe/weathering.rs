// SPDX-License-Identifier: MPL-2.0
//! Drainage-connected incision, contour benches and resolved bedrock roughness.

use crate::{
    HeightField,
    hydrology::{compute_flow_accumulation, d8_receiver},
    noise::{NoiseConfig, sample_noise_2d},
};

pub(super) struct HillsideWeathering {
    pub channel_depth_m: f32,
    pub channel_area_m2: f32,
    pub terrace_rise_m: f32,
    pub terrace_strength: f32,
    pub rock_relief_m: f32,
}

fn ramp(low: f32, high: f32, value: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(super) fn add_hillside_relief(
    base: &HeightField,
    weathering: HillsideWeathering,
    seed: u64,
    relief: &mut [f32],
) {
    let area = compute_flow_accumulation(base);
    let connected = drains_off_tile(base);
    let cell = base.cell_size;
    let warp = NoiseConfig {
        seed,
        frequency: 1.0 / (weathering.terrace_rise_m * 10.0).max(cell * 10.0),
        amplitude: 1.0,
        octaves: 2,
        ..Default::default()
    };
    let rock = NoiseConfig {
        seed: seed ^ 0x24ad1c39,
        frequency: 1.0 / (cell * 8.0).max(3.0),
        amplitude: 1.0,
        octaves: 2,
        ..Default::default()
    };

    let width = base.width as usize;
    for z in 1..base.height - 1 {
        for x in 1..base.width - 1 {
            let i = z as usize * width + x as usize;
            let elevation = base.data[i];
            let [west, east, north, south] =
                [i - 1, i + 1, i - width, i + width].map(|neighbor| base.data[neighbor]);
            let slope = ((east - west) / (2.0 * cell)).hypot((south - north) / (2.0 * cell));
            let convexity = (4.0 * elevation - west - east - north - south) / (4.0 * cell);
            let watershed = if connected[i] {
                area[i] / weathering.channel_area_m2
            } else {
                0.0
            };
            // Contributing area grows down a D8 route, so the incision is
            // monotone downstream and does not dam the channel with a noise crest.
            let incision = weathering.channel_depth_m * ramp(0.8, 4.0, watershed);
            let dry_interfluve = 1.0 - ramp(0.45, 1.8, watershed);
            let moderate_slope = ramp(0.07, 0.22, slope) * (1.0 - ramp(0.72, 1.25, slope));
            let point = base.cell_world_pos(x, z);

            // Warp the phase of the bedding, preserving a continuous riser
            // between benches. At zero strength the source contour is unchanged.
            let rise = weathering.terrace_rise_m;
            let phase = (elevation / rise + sample_noise_2d(point, &warp) * 0.24).rem_euclid(1.0);
            let bench = (ramp(0.29, 0.71, phase) - phase)
                * rise
                * weathering.terrace_strength
                * moderate_slope
                * dry_interfluve;
            let exposed = ramp(0.22, 0.78, slope + convexity.clamp(-0.2, 0.3));
            let chips =
                weathering.rock_relief_m * sample_noise_2d(point, &rock) * exposed * dry_interfluve;
            relief[i] += bench + chips - incision;
        }
    }
}

/// The strict-downhill graph is acyclic. Label each unseen chain from its
/// terminal back to its head, distinguishing an open outlet from an inland sink.
fn drains_off_tile(base: &HeightField) -> Vec<bool> {
    let width = base.width as usize;
    let height = base.height as usize;
    let mut resolved = vec![None; base.data.len()];
    let mut chain = Vec::new();
    for start in 0..base.data.len() {
        let mut current = start;
        let reaches_edge = loop {
            if let Some(result) = resolved[current] {
                break result;
            }
            chain.push(current);
            let [x, z] = [current % width, current / width];
            if x == 0 || z == 0 || x == width - 1 || z == height - 1 {
                break true;
            }
            let Some(receiver) = d8_receiver(base, current) else {
                break false;
            };
            current = receiver;
        };
        for index in chain.drain(..) {
            resolved[index] = Some(reaches_edge);
        }
    }
    resolved
        .into_iter()
        .map(|result| result.unwrap_or(false))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec2;

    #[test]
    fn downhill_incision_reaches_an_exit_and_avoids_closed_depressions() {
        let field = |closed: bool| {
            let mut base = HeightField::new(17, 17, Vec2::ZERO, 1.0).unwrap();
            for z in 0..base.height {
                for x in 0..base.width {
                    let valley = (x as f32 - 8.0).abs() * 0.35;
                    let grade = if closed {
                        (z as f32 - 8.0).abs()
                    } else {
                        z as f32
                    } * 0.23;
                    base.data[(z * base.width + x) as usize] = valley + grade;
                }
            }
            base
        };
        let cook = |base: &HeightField| {
            let mut delta = vec![0.0; base.data.len()];
            add_hillside_relief(
                base,
                HillsideWeathering {
                    channel_depth_m: 0.5,
                    channel_area_m2: 12.0,
                    terrace_rise_m: 1.0,
                    terrace_strength: 0.0,
                    rock_relief_m: 0.0,
                },
                3,
                &mut delta,
            );
            delta
        };
        let open = field(false);
        let delta = cook(&open);
        assert!(delta[17 * 2 + 8] < -0.2);
        assert!(delta[17 + 8] <= delta[17 * 2 + 8]);
        let closed = field(true);
        assert_eq!(cook(&closed)[17 * 8 + 8], 0.0);
        assert_eq!(cook(&closed)[17 * 7 + 8], 0.0);
    }
}

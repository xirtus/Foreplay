// SPDX-License-Identifier: MPL-2.0
//! Sand thrown up by feet, falls and slabs: balls of dust that grow, thin out and go with the wind.

use super::super::render::Puff;
use bevy_math::Vec3;

/// One ball of dust.
#[derive(Clone, Copy, Debug)]
pub struct Dust {
    pub at: Vec3,
    /// m/s.
    pub by: Vec3,
    pub age: f32,
    /// Seconds until nothing is left.
    pub last: f32,
    /// 1 is what a galloping foot throws up.
    pub wide: f32,
    pub seed: f32,
}

/// All of them go on: thrown up they soon drift with the `wind`, m/s.
pub fn drift(dust: &mut Vec<Dust>, wind: Vec3, time: f32, dt: f32) {
    for d in dust.iter_mut() {
        d.age += dt;
        let blow = Vec3::new(wind.x * (1.0 + 0.35 * (time * 1.7 + d.seed).sin()), wind.y, wind.z + 0.6 * (d.seed * 9.0).sin());
        d.by += (blow - d.by) * (dt * 2.2).min(1.0);
        d.at += d.by * dt;
    }
    dust.retain(|d| d.age < d.last);
}

/// For the drawing, nearest to the eye first.
pub fn puffs(dust: &[Dust], eye: Vec3) -> Vec<Puff> {
    let mut puffs: Vec<Puff> = dust
        .iter()
        .map(|d| {
            let a = d.age / d.last;
            let radius = 0.16 + (0.55 + 0.75 * d.wide) * a.sqrt();
            Puff { at: d.at + Vec3::Y * radius * 0.3, radius, thick: 1.5 * d.wide * (1.0 - a).powi(2) * (a * 14.0).min(1.0) / (1.0 + 3.0 * a), seed: d.seed }
        })
        .collect();
    puffs.sort_by(|a, b| a.at.distance_squared(eye).total_cmp(&b.at.distance_squared(eye)));
    puffs
}

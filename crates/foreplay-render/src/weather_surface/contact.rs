// SPDX-License-Identifier: MPL-2.0
//! CPU material finish for procedural contact patches. Inputs come from the
//! support owner's persistent height and transfer fields, in meters.

use bevy_math::{Vec2, Vec3};

/// Output in linear RGB, with ambient occlusion expressed as a blocked fraction.
/// The preview color includes local relief lighting. PBR consumers can use
/// the unlit albedo with the normal, roughness and occlusion instead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactFinish {
    pub rgb: [f32; 3],
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub occlusion: f32,
    pub normal: [f32; 3],
}

/// Neighbor heights are relative to the center, ordered −X, +X, −Z, +Z.
#[derive(Debug, Clone, Copy)]
pub struct ContactPatch {
    pub rise_m: [f32; 4],
    pub pitch_m: f32,
    pub compression: f32,
    pub wetness: f32,
    pub residue_rgb: [f32; 3],
    /// Dimensionless extinction integrated through the deposited material.
    pub optical_depth: f32,
}

// World-locked value noise. Suppress each octave as it falls below two pixels.
pub(super) fn grain(xz: Vec2, wavelength: f32, pixel: f32) -> f32 {
    let gain = (2.0 - 4.0 * pixel / wavelength).clamp(0.0, 1.0);
    if gain == 0.0 {
        return 0.0;
    }
    let p = xz / wavelength;
    let i = p.floor().as_ivec2();
    let f = p - p.floor();
    let s = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let lattice = |x: u32, z: u32| {
        let mut h = (i.x as u32).wrapping_add(x).wrapping_mul(0x9e3779b1)
            ^ (i.y as u32).wrapping_add(z).wrapping_mul(0x85ebca6b);
        h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
        (h ^ (h >> 15)) as f32 * (2.0 / u32::MAX as f32) - 1.0
    };
    let row = |z| lattice(0, z) * (1.0 - s.x) + lattice(1, z) * s.x;
    gain * (row(0) * (1.0 - s.y) + row(1) * s.y)
}

impl ContactPatch {
    /// Resolve material variation, local cavity occlusion and relief relative to
    /// a flat surface under the same light. Sun direction points toward the sun.
    pub fn finish(
        &self,
        xz: [f32; 2],
        rgb: [f32; 3],
        pixel_width_m: f32,
        sun: [f32; 3],
    ) -> ContactFinish {
        let xz = Vec2::from_array(xz);
        let pixel = pixel_width_m.max(0.0);
        let pitch = self.pitch_m.max(0.0001);
        let [l, r, b, f] = self.rise_m.map(|h| h / pitch);
        let normal = Vec3::new(l - r, 2.0, b - f).normalize_or(Vec3::Y);
        let sun = Vec3::from_array(sun).normalize_or(Vec3::Y);
        let occlusion = ((l + r + b + f) * 0.16).clamp(0.0, 0.65);
        let horizon = (sun.x * if sun.x > 0.0 { r } else { -l }
            + sun.z * if sun.z > 0.0 { f } else { -b }
            - sun.y.max(0.0))
        .clamp(0.0, 1.0);
        let patch = grain(xz, 0.48, pixel);
        let clumps = grain(xz, 0.035, pixel);
        let grit = grain(xz, 0.0025, pixel);
        let flecks = 1.0 + 0.17 * patch + 0.46 * clumps + 0.37 * grit;
        let film = 1.0 - (-self.optical_depth.max(0.0) * flecks).exp();
        let wet = self.wetness.clamp(0.0, 1.0);
        let pressure = self.compression.clamp(0.0, 1.0);
        let wear = pressure.max(wet).max(film);
        let variation = (0.052 * patch + 0.085 * clumps + 0.12 * grit) * wear;
        let albedo = Vec3::from_array(rgb).lerp(Vec3::from_array(self.residue_rgb), film)
            * (1.0 - 0.32 * wet - 0.08 * pressure + variation);
        let local = (0.48 * (1.0 - occlusion) + 0.52 * normal.dot(sun).max(0.0) * (1.0 - horizon))
            / (0.48 + 0.52 * sun.y.max(0.0));
        ContactFinish {
            rgb: (albedo * local).to_array(),
            albedo: albedo.to_array(),
            roughness: (0.87 - 0.54 * wet - 0.15 * pressure + variation).clamp(0.07, 1.0),
            occlusion,
            normal: normal.to_array(),
        }
    }
}

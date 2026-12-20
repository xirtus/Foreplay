// SPDX-License-Identifier: MPL-2.0
//! RockForge masks drive MatSynth tile channels and the baked surface fallback.

use std::ops::Deref;

use bevy_math::{Vec2, Vec3};
use foreplay_core::{rock_forge::RockForgeVertex, seed_tree_pcg::splitmix64};
use foreplay_ir::{
    rock_finish::RockMaterialProfile,
    rock_recipe::{
        MAX_ROCK_ATTRIBUTE_SPLATS, RockAttributeSplat, RockFormation, RockRecipe, RockSplatTarget,
    },
};

use super::{
    MATSYNTH_TILE_DIM, MATSYNTH_TILE_TEXELS, MatsynthCausalTile, MatsynthGaussianRelief,
    MatsynthTexel32,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RockMaterialMasks {
    pub mineral: f32,
    pub strata: f32,
    pub deposition: f32,
    pub crevice_ao: f32,
    pub fracture_age: f32,
    pub moisture: f32,
    pub erosion: f32,
    pub coatings: [f32; 3],
}

impl From<&RockForgeVertex> for RockMaterialMasks {
    fn from(vertex: &RockForgeVertex) -> Self {
        Self {
            mineral: vertex.mineral,
            strata: vertex.strata,
            deposition: vertex.deposition,
            crevice_ao: vertex.crevice_ao,
            fracture_age: vertex.fracture_age,
            moisture: vertex.moisture,
            erosion: vertex.erosion,
            coatings: vertex.coatings,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RockSurfaceSample {
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub ao: f32,
    pub height_m: f32,
    /// Partial derivative in the geometry frame with the interpolated masks held fixed.
    pub height_gradient: Vec3,
    pub frost: f32,
}

/// One Gaussian footprint and its target channel, shared by the CPU and shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LiveRockSplat {
    center_strength: [f32; 4],
    inverse_sigma_channel: [f32; 4],
}

impl From<RockAttributeSplat> for LiveRockSplat {
    fn from(splat: RockAttributeSplat) -> Self {
        let channel = match splat.target {
            RockSplatTarget::Moisture => 0.0,
            RockSplatTarget::Oxidation => 1.0,
            RockSplatTarget::Lichen => 2.0,
            RockSplatTarget::Salt => 3.0,
        };
        Self {
            center_strength: Vec3::from_array(splat.center_m)
                .extend(splat.strength)
                .to_array(),
            inverse_sigma_channel: Vec3::from_array(splat.sigma_m)
                .recip()
                .extend(channel)
                .to_array(),
        }
    }
}

/// MatSynth parameters and bounded attribute splats for one static rock draw.
/// Material coordinates and interpolated geological masks use the unused skinning
/// channels of that draw, so the vertex and index buffers keep their existing stride.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LiveRockMaterial {
    pub base_grain: [f32; 4],
    pub bedding: [f32; 4],
    pub field: [f32; 4],
    pub optics: [f32; 4],
    pub relief: [f32; 4],
    pub strata: [f32; 4],
    pub splats: [LiveRockSplat; MAX_ROCK_ATTRIBUTE_SPLATS],
}

impl RockMaterialMasks {
    pub fn packed(self) -> [u32; 4] {
        let pack =
            |v: [f32; 4]| u32::from_le_bytes(v.map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8));
        [
            pack([self.mineral, self.strata, self.deposition, self.crevice_ao]),
            pack([self.fracture_age, self.moisture, self.erosion, 0.0]),
            pack([self.coatings[0], self.coatings[1], self.coatings[2], 0.0]),
            0,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RockReliefFit {
    pub lobes: usize,
    pub rms_error_m: f32,
    pub peak_error_m: f32,
}

/// Compare a bounded Gaussian relief against the MatSynth source samples.
/// The caller can keep the ordinary tile if its fitted error exceeds the material's budget.
pub fn fit_rock_relief(
    tile: &MatsynthCausalTile,
    max_lobes: usize,
) -> Option<(MatsynthGaussianRelief, RockReliefFit)> {
    let relief = tile.fit_gaussian_relief(max_lobes)?;
    let step = tile.size_m() / (MATSYNTH_TILE_DIM - 1) as f32;
    let mut sum_squared = 0.0;
    let mut peak_error_m = 0.0_f32;
    for (index, texel) in tile.texels.iter().enumerate() {
        let p = Vec2::new(
            (index % MATSYNTH_TILE_DIM) as f32 * step,
            (index / MATSYNTH_TILE_DIM) as f32 * step,
        )
        .min(Vec2::splat(tile.size_m()));
        let error = relief.sample(p, [0.0; 3])?.height_m - texel.albedo_height[3];
        sum_squared += error * error;
        peak_error_m = peak_error_m.max(error.abs());
    }
    let receipt = RockReliefFit {
        lobes: relief.lobe_count(),
        rms_error_m: (sum_squared / MATSYNTH_TILE_TEXELS as f32).sqrt(),
        peak_error_m,
    };
    Some((relief, receipt))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RockMaterial {
    profile: RockMaterialProfile,
    grain_scale_m: f32,
    bedding_direction: Vec3,
    bedding_normal: Vec3,
    geology_origin_m: Vec3,
    formation: RockFormation,
    mineral_seed: u64,
    relief_m: f32,
    bed_spacing_m: f32,
    face_detail_m: f32,
    fold_amplitude_m: f32,
    rib_definition: f32,
    splats: [LiveRockSplat; MAX_ROCK_ATTRIBUTE_SPLATS],
}

impl Deref for RockMaterial {
    type Target = RockMaterialProfile;

    fn deref(&self) -> &Self::Target {
        &self.profile
    }
}

impl RockMaterial {
    #[must_use]
    pub fn live(&self) -> LiveRockMaterial {
        use RockFormation::*;
        let lithology = if matches!(
            self.formation,
            LayeredSandstone | Shale | SlateSlabs | Gneiss | Limestone
        ) {
            1.5
        } else {
            0.0
        };
        let tint = match self.formation {
            LayeredSandstone | Limestone => 0.26,
            Shale | Gneiss => 0.15,
            _ => 0.0,
        };
        let seed = (self.mineral_seed as u32) & 0x00ff_ffff;
        LiveRockMaterial {
            base_grain: Vec3::from_array(self.base_color)
                .extend(self.grain_scale_m)
                .to_array(),
            bedding: self.bedding_normal.extend(lithology).to_array(),
            field: self.geology_origin_m.extend(seed as f32).to_array(),
            optics: [
                self.transmission,
                self.scattering,
                if self.formation == BlockyGranite {
                    0.36
                } else {
                    0.20
                },
                tint,
            ],
            relief: [self.relief_m, self.bed_spacing_m, self.face_detail_m, self.fold_amplitude_m],
            strata: [self.rib_definition, 0.0, 0.0, 0.0],
            splats: self.splats,
        }
    }

    #[must_use]
    pub fn from_recipe(recipe: &RockRecipe) -> Self {
        let (strike_sin, strike_cos) = recipe.bedding_strike_deg.to_radians().sin_cos();
        let (dip_sin, dip_cos) = recipe.bedding_dip_deg.to_radians().sin_cos();
        let grain_scale_m: f32 = match recipe.formation {
            RockFormation::LayeredSandstone => 0.0035,
            RockFormation::BlockyGranite | RockFormation::Gneiss => 0.008,
            RockFormation::SlateSlabs | RockFormation::Shale => 0.002,
            RockFormation::ColumnarBasalt | RockFormation::Limestone => 0.005,
            _ => 0.003,
        };
        Self {
            profile: RockMaterialProfile::from_recipe(recipe),
            grain_scale_m: grain_scale_m.min((recipe.diameter_m * 0.085).max(0.001)),
            bedding_direction: Vec3::new(strike_cos, 0.0, strike_sin),
            bedding_normal: Vec3::new(-strike_sin * dip_sin, dip_cos, strike_cos * dip_sin),
            geology_origin_m: Vec3::from_array(recipe.geology_origin_m),
            formation: recipe.formation,
            mineral_seed: splitmix64(recipe.shape_seed.unwrap_or(recipe.seed)),
            relief_m: recipe.structure.surface_relief_m.unwrap_or_default(),
            bed_spacing_m: recipe.strata_spacing_m.unwrap_or(0.32),
            face_detail_m: recipe.structure.face_detail_m.unwrap_or_default(),
            fold_amplitude_m: recipe.structure.fold_amplitude_m.unwrap_or_default(),
            rib_definition: recipe.structure.rib_definition.unwrap_or_default(),
            splats: std::array::from_fn(|index| {
                recipe
                    .attribute_splats
                    .get(index)
                    .copied()
                    .map(LiveRockSplat::from)
                    .unwrap_or_default()
            }),
        }
    }

    /// Sample at a recipe-relative position. Include a fractured piece's assembly offset.
    #[must_use]
    pub fn sample(&self, position_m: Vec3, mut masks: RockMaterialMasks) -> RockSurfaceSample {
        for splat in self
            .splats
            .iter()
            .filter(|splat| splat.center_strength[3] > 0.0)
        {
            let center = Vec3::from_slice(&splat.center_strength);
            let inverse_sigma = Vec3::from_slice(&splat.inverse_sigma_channel);
            let delta = (position_m - center) * inverse_sigma;
            let weight = splat.center_strength[3] * (-0.5 * delta.length_squared()).exp();
            let channel = splat.inverse_sigma_channel[3] as usize;
            let mask = if channel == 0 {
                &mut masks.moisture
            } else {
                &mut masks.coatings[channel - 1]
            };
            *mask += (1.0 - *mask) * weight;
        }
        let world = position_m.as_dvec3() + self.geology_origin_m.as_dvec3();
        let lithology = match self.formation {
            RockFormation::LayeredSandstone
            | RockFormation::Shale
            | RockFormation::SlateSlabs
            | RockFormation::Gneiss
            | RockFormation::Limestone => 1.5,
            _ => 0.0,
        };
        let n = self.bedding_normal.as_dvec3();
        let grain_frame = world + n * (world.dot(n) * lithology);
        let sample = |scale_m: f32, salt: u64| {
            let (value, gradient) =
                lattice(grain_frame / f64::from(scale_m), self.mineral_seed ^ salt);
            let normal_gradient = self.bedding_normal * gradient.dot(self.bedding_normal);
            (
                value,
                (gradient + normal_gradient * lithology as f32) / scale_m,
            )
        };
        let (grain, grain_gradient) = sample(self.grain_scale_m, 1);
        let (pore, pore_gradient) = sample(self.grain_scale_m * 2.9, 2);
        let (mottle, _) = sample(self.grain_scale_m * 20.0, 3);
        let (stain, _) = sample(self.grain_scale_m * 64.0, 4);
        let base = Vec3::from_array(self.base_color);
        let wetness = masks.moisture.clamp(0.0, 1.0);
        let hollows = 1.0 - masks.crevice_ao.clamp(0.0, 1.0);
        let fresh_face = 1.0 - masks.fracture_age;
        let dust = (masks.deposition * (1.0 - wetness) * masks.fracture_age).clamp(0.0, 1.0);
        let surviving_relief = 1.0 - masks.erosion * 0.6;
        let pit = (0.42 - pore).max(0.0);
        let relief = ((grain - 0.5) * 0.45 - pit * pit * 4.0) * surviving_relief - hollows * 0.3;
        let relief_gradient =
            (grain_gradient * 0.45 + pore_gradient * (8.0 * pit)) * surviving_relief;

        if self.transmission > 0.0 {
            let frost = ((grain * 0.55 + masks.erosion * 0.3 + hollows * 0.15) * self.scattering)
                .clamp(0.0, 1.0);
            return RockSurfaceSample {
                albedo: base.lerp(Vec3::splat(0.87), frost * 0.42).to_array(),
                roughness: (self.roughness + frost * 0.32).clamp(0.023, 1.0),
                ao: 1.0,
                height_m: relief * self.grain_scale_m * frost * 0.10,
                height_gradient: (relief_gradient * frost
                    + grain_gradient * (0.55 * self.scattering * relief))
                    * (self.grain_scale_m * 0.10),
                frost,
            };
        }

        let bed_response = (masks.strata - 0.5) * (0.05 + lithology as f32 * 0.16);
        let grain_contrast = if self.formation == RockFormation::BlockyGranite {
            0.36
        } else {
            0.20
        };
        let tone = 0.72
            + bed_response
            + 0.15 * masks.mineral
            + grain_contrast * grain
            + 0.26 * mottle
            + 0.08 * fresh_face;
        let patina = ((stain - 0.42) * 0.8 + (mottle - 0.5) * 0.20).max(0.0)
            * masks.fracture_age
            * (1.0 - wetness * 0.35);
        let bed_tint = (1.0 - masks.strata).clamp(0.0, 1.0)
            * match self.formation {
                RockFormation::LayeredSandstone | RockFormation::Limestone => 0.26,
                RockFormation::Shale | RockFormation::Gneiss => 0.15,
                _ => 0.0,
            };
        let bed_color = base.lerp(base * Vec3::new(0.93, 0.78, 0.62), bed_tint);
        let oxide = base * Vec3::new(1.26, 0.86, 0.51);
        let dust_color = Vec3::new(0.40, 0.36, 0.29);
        let relief_scale =
            self.grain_scale_m * self.roughness * if lithology > 0.0 { 0.45 } else { 0.55 };
        let albedo = (bed_color.lerp(oxide, patina) * (tone * (1.0 - pit * 0.66)))
            .lerp(dust_color, dust * 0.25)
            * (1.0 - 0.28 * wetness);
        let [oxide_cover, lichen, salt] = masks.coatings;
        let tinted = albedo
            .lerp(
                Vec3::new(0.46, 0.17, 0.065) * (0.77 + mottle * 0.4),
                oxide_cover * 0.75,
            )
            .lerp(
                Vec3::new(0.22, 0.29, 0.08) * (0.55 + mottle * 0.7),
                lichen * (0.55 + pore * 0.4),
            )
            .lerp(Vec3::new(0.71, 0.68, 0.59), salt * (0.25 + grain * 0.52));
        RockSurfaceSample {
            albedo: tinted.clamp(Vec3::ZERO, Vec3::ONE).to_array(),
            roughness: (self.roughness + pit * 0.16 + (grain - 0.5) * 0.12 + dust * 0.10
                - wetness * 0.28
                + salt * 0.14
                + lichen * 0.09)
                .clamp(0.035, 1.0),
            ao: masks.crevice_ao.clamp(0.0, 1.0),
            height_m: relief * relief_scale,
            height_gradient: relief_gradient * relief_scale,
            frost: 0.0,
        }
    }

    /// Bake a local patch whose support frame already lies on the source geometry.
    pub fn write_tile(
        &self,
        tile: &mut MatsynthCausalTile,
        mut masks_at: impl FnMut(Vec3) -> RockMaterialMasks,
    ) {
        let (t, b, _) = tile.tangent_frame();
        let grain = self.bedding_direction;
        let grain_2d = Vec2::new(grain.dot(t), grain.dot(b))
            .normalize_or(Vec2::X)
            .to_array();
        let origin = tile.world_origin();
        let size = tile.size_m();
        for (index, texel) in tile.texels.iter_mut().enumerate() {
            let u = (index % MATSYNTH_TILE_DIM) as f32;
            let v = (index / MATSYNTH_TILE_DIM) as f32;
            let p = origin + (t * u + b * v) * (size / (MATSYNTH_TILE_DIM - 1) as f32);
            let sample = self.sample(p, masks_at(p));
            *texel = MatsynthTexel32 {
                albedo_height: [
                    sample.albedo[0],
                    sample.albedo[1],
                    sample.albedo[2],
                    sample.height_m,
                ],
                rough_ao_grain: [sample.roughness, sample.ao, grain_2d[0], grain_2d[1]],
            };
        }
        let reflectance = (self.ior - 1.0) / (self.ior + 1.0);
        tile.height_bounds_f0[2] = reflectance * reflectance;
        tile.height_bounds_f0[3] = self.scattering;
        tile.recompile_holoprism_and_brdf(None);
    }
}

/// C² continuous volume noise with analytic partial derivatives. Modelling
/// grain in metres keeps it fixed when a formation is cropped into fragments.
fn lattice(p: bevy_math::DVec3, seed: u64) -> (f32, Vec3) {
    let lower = p.floor();
    let f = (p - lower).as_vec3();
    let blend = f * f * f * (f * (f * 6.0 - Vec3::splat(15.0)) + Vec3::splat(10.0));
    let derivative = f * f * (f - Vec3::ONE) * (f - Vec3::ONE) * 30.0;
    let [x0, y0, z0] = lower.to_array().map(|v| v as i64);
    let mut value = 0.0;
    let mut gradient = Vec3::ZERO;
    for x in 0..=1_i64 {
        for y in 0..=1_i64 {
            for z in 0..=1_i64 {
                let mut bits = (seed as u32 & 0x00ff_ffff)
                    ^ ((x0 + x) as u32).wrapping_mul(0x8da6_b343)
                    ^ ((y0 + y) as u32).wrapping_mul(0xd816_3841)
                    ^ ((z0 + z) as u32).wrapping_mul(0xcb1a_b31f);
                bits = (bits ^ (bits >> 16)).wrapping_mul(0x7feb_352d);
                bits = (bits ^ (bits >> 15)).wrapping_mul(0x846c_a68b);
                let sample = ((bits ^ (bits >> 16)) >> 8) as f32 / 16_777_215.0;
                let side = Vec3::new(x as f32, y as f32, z as f32);
                let weight = (Vec3::ONE - side) * (Vec3::ONE - blend) + side * blend;
                let signed = derivative * (side * 2.0 - Vec3::ONE);
                value += sample * weight.x * weight.y * weight.z;
                gradient += sample
                    * signed
                    * Vec3::new(
                        weight.y * weight.z,
                        weight.x * weight.z,
                        weight.x * weight.y,
                    );
            }
        }
    }
    (value, gradient)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rock_material_gaussian_splats_blend_independent_local_attributes() {
        let base = RockRecipe::default();
        let reference = RockMaterial::from_recipe(&base);
        let modified = RockMaterial::from_recipe(&RockRecipe {
            attribute_splats: vec![
                RockAttributeSplat {
                    target: RockSplatTarget::Moisture,
                    center_m: [0.0; 3],
                    sigma_m: [0.2, 0.45, 0.2],
                    strength: 0.9,
                },
                RockAttributeSplat {
                    target: RockSplatTarget::Oxidation,
                    center_m: [0.0; 3],
                    sigma_m: [0.2, 0.45, 0.2],
                    strength: 0.7,
                },
            ],
            ..base
        });
        let masks = RockMaterialMasks {
            mineral: 0.5,
            strata: 0.5,
            deposition: 0.0,
            crevice_ao: 1.0,
            fracture_age: 0.3,
            moisture: 0.0,
            erosion: 0.0,
            coatings: [0.0; 3],
        };
        let at = modified.sample(Vec3::ZERO, masks);
        let dry = reference.sample(Vec3::ZERO, masks);
        assert!(at.roughness + 0.2 < dry.roughness);
        assert!(at.albedo[0] / at.albedo[1] > dry.albedo[0] / dry.albedo[1]);
        let far = Vec3::X * 2.0;
        assert_eq!(modified.sample(far, masks), reference.sample(far, masks));
        assert_eq!(modified.live().splats[1].inverse_sigma_channel[3], 1.0);
    }

    #[test]
    fn rock_material_bakes_wet_and_dry_masks_into_matsynth_channels() {
        let material = RockMaterial::from_recipe(&RockRecipe::default());
        let masks = RockMaterialMasks {
            mineral: 0.5,
            strata: 0.3,
            deposition: 0.2,
            crevice_ao: 0.8,
            fracture_age: 0.6,
            moisture: 0.0,
            erosion: 0.25,
            coatings: [0.0; 3],
        };
        let wet = RockMaterialMasks {
            moisture: 1.0,
            ..masks
        };
        let dark = material.sample(Vec3::ZERO, wet);
        let dry = material.sample(Vec3::ZERO, masks);
        assert!(dark.roughness < dry.roughness);
        assert!(dark.albedo.iter().zip(dry.albedo).all(|(a, b)| *a < b));
        let delta = Vec3::X * 0.000_01;
        let central_difference = (material.sample(delta, masks).height_m
            - material.sample(-delta, masks).height_m)
            / (2.0 * delta.x);
        assert!((dry.height_gradient.x - central_difference).abs() < 0.001);
        let mut tile = MatsynthCausalTile::new(Vec3::ZERO, 0.1, 0, 0, 0);
        material.write_tile(&mut tile, |point| if point.x < 0.05 { wet } else { masks });
        assert!(tile.texels[0].rough_ao_grain[0] < tile.texels[15].rough_ao_grain[0]);
        assert_eq!(tile.texels[0].rough_ao_grain[1], wet.crevice_ao);
        assert!(tile.height_bounds_f0[0] < tile.height_bounds_f0[1]);
        let (_, base) = fit_rock_relief(&tile, 0).unwrap();
        let (_, fit) = fit_rock_relief(&tile, 12).unwrap();
        assert!(fit.lobes > 0);
        assert!(fit.rms_error_m < base.rms_error_m);
    }
}

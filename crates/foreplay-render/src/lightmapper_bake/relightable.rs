// SPDX-License-Identifier: MPL-2.0
//! Reference bake for fixed geometry, a fixed sky, and switchable emitters.

use std::mem::size_of;
use std::time::Instant;

use thiserror::Error;

use super::{
    LightmapBakeConfig, LightmapBakeInput, LightmapBakeOutput, LightmapSh1Texel, LightmapTexel,
    Sh9Probe, bake_lightmap_cpu, denoise_lightmap_cpu, unpack_output,
};

mod cooked_probes;
pub use cooked_probes::{CookedRelightableProbes, CookedRelightableProbesError};

const MAX_GROUPS: usize = 16;
const MAX_RETAINED_BYTES: usize = 128 * 1024 * 1024;

/// Indices into the original bake input. A light or triangle belongs to at most one group.
/// A grouped triangle contributes switchable emission while its shape and reflectance stay fixed.
#[derive(Clone, Copy, Debug, Default)]
pub struct LightmapEmitterGroup<'a> {
    pub light_indices: &'a [usize],
    pub emissive_triangle_indices: &'a [usize],
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RelightableBakeError {
    #[error("relightable reference bake exceeds its emitter-group or retained-atlas budget")]
    BudgetExceeded,
    #[error("invalid or repeated emitter index")]
    InvalidEmitterIndex,
    #[error("relightable bake needs finite, nonnegative RGB radiometry")]
    InvalidRadiometry,
    #[error("expected one finite, nonnegative RGB multiplier per emitter group")]
    InvalidGroupMultipliers,
    #[error("relightable lightmap composition produced nonfinite coefficients")]
    NonfiniteOutput,
}

/// Directional light and probe coefficients that share one bake geometry and sampling seed.
/// The base contains the sky and all ungrouped emitters. Each group contains only its own light.
#[derive(Clone, Debug)]
pub struct RelightableLightmap {
    config: LightmapBakeConfig,
    base: LightmapBakeOutput,
    groups: Vec<LightmapBakeOutput>,
}

impl RelightableLightmap {
    #[must_use]
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// Recombine directional SH1 and optional SH9 probes using linear-light RGB multipliers.
    /// A zero multiplier turns a group off. A unit multiplier restores its baked contribution.
    /// Composition uses the existing bake denoiser after summation and performs no ray traversal.
    pub fn compose(
        &self,
        group_rgb: &[[f32; 3]],
    ) -> Result<LightmapBakeOutput, RelightableBakeError> {
        if group_rgb.len() != self.groups.len()
            || !group_rgb.iter().flatten().all(nonnegative_finite)
        {
            return Err(RelightableBakeError::InvalidGroupMultipliers);
        }

        let start = Instant::now();
        let base = &self.base;
        let mut texels_sh: Vec<_> = (0..base.texels.len())
            .map(|idx| LightmapSh1Texel {
                sh0: base.sh0_irradiance[idx],
                sh1_x: base.sh1_x[idx],
                sh1_y: base.sh1_y[idx],
                sh1_z: base.sh1_z[idx],
            })
            .collect();
        let mut probes = base.probe_volume.clone();

        for (group, multiplier) in self.groups.iter().zip(group_rgb) {
            if *multiplier == [0.0; 3] {
                continue;
            }
            for (idx, texel) in texels_sh.iter_mut().enumerate() {
                add_rgb(&mut texel.sh0, group.sh0_irradiance[idx], multiplier);
                add_rgb(&mut texel.sh1_x, group.sh1_x[idx], multiplier);
                add_rgb(&mut texel.sh1_y, group.sh1_y[idx], multiplier);
                add_rgb(&mut texel.sh1_z, group.sh1_z[idx], multiplier);
            }
            if let (Some(dst), Some(src)) = (&mut probes, &group.probe_volume) {
                for (dst, src) in dst.probes.iter_mut().zip(&src.probes) {
                    for (dst, src) in dst.sh.iter_mut().zip(src.sh) {
                        add_rgb(dst, src, multiplier);
                    }
                }
            }
        }

        if self.config.denoise_enabled {
            texels_sh = denoise_lightmap_cpu(
                &self.config,
                base.width,
                base.height,
                &base.texels,
                &texels_sh,
            );
        }
        let texels_finite = texels_sh.iter().all(|texel| {
            [texel.sh0, texel.sh1_x, texel.sh1_y, texel.sh1_z]
                .iter()
                .flatten()
                .all(|value| value.is_finite())
        });
        let probes_finite = probes.as_ref().is_none_or(|volume| {
            volume
                .probes
                .iter()
                .all(|probe| probe.sh.iter().flatten().all(|value| value.is_finite()))
        });
        if !texels_finite || !probes_finite {
            return Err(RelightableBakeError::NonfiniteOutput);
        }
        Ok(unpack_output(
            base.width,
            base.height,
            base.texels.clone(),
            &texels_sh,
            probes,
            start,
            false,
        ))
    }
}

/// Bake isolated emitter groups using the conventional CPU lightmapper and a shared seed.
/// The base includes the input sky once. Group passes set sky energy to zero and mask the
/// other emitters without changing reflectance, triangle ordering, or occlusion. These maps
/// cover fixed source positions and geometry, with up to 16 groups and 128 MiB retained data.
pub fn bake_relightable_lightmap_cpu(
    input: &LightmapBakeInput,
    groups: &[LightmapEmitterGroup<'_>],
) -> Result<RelightableLightmap, RelightableBakeError> {
    validate_budget(input, groups.len())?;
    if !input.config.sky_color.iter().all(nonnegative_finite)
        || !nonnegative_finite(&input.config.sky_energy)
        || !input
            .lights
            .iter()
            .flat_map(|light| light.color_and_energy.iter())
            .all(nonnegative_finite)
        || !input.triangles.iter().all(|tri| {
            tri.albedo[..3]
                .iter()
                .chain(&tri.emissive[..3])
                .all(nonnegative_finite)
        })
    {
        return Err(RelightableBakeError::InvalidRadiometry);
    }

    let mut light_owners = vec![None; input.lights.len()];
    let mut triangle_owners = vec![None; input.triangles.len()];
    for (group_id, group) in groups.iter().enumerate() {
        set_owners(&mut light_owners, group.light_indices, group_id)?;
        set_owners(
            &mut triangle_owners,
            group.emissive_triangle_indices,
            group_id,
        )?;
    }

    let bake_layer = |owner: Option<usize>| {
        let mut layer = input.clone();
        // Bilateral weights depend on combined RGB luminance, so denoise only after composing.
        layer.config.denoise_enabled = false;
        if owner.is_some() {
            layer.config.sky_energy = 0.0;
        }
        layer.lights = input
            .lights
            .iter()
            .zip(&light_owners)
            .filter_map(|(&light, &light_owner)| (light_owner == owner).then_some(light))
            .collect();
        for (triangle, &triangle_owner) in layer.triangles.iter_mut().zip(&triangle_owners) {
            if triangle_owner != owner {
                triangle.emissive[..3].fill(0.0);
            }
        }
        bake_lightmap_cpu(&layer)
    };

    Ok(RelightableLightmap {
        config: input.config,
        base: bake_layer(None),
        groups: (0..groups.len()).map(|idx| bake_layer(Some(idx))).collect(),
    })
}

fn validate_budget(
    input: &LightmapBakeInput,
    group_count: usize,
) -> Result<(), RelightableBakeError> {
    let width = u64::from(input.config.width.max(1));
    let height = u64::from(input.config.height.max(1));
    let probe_count = input
        .probe_volume
        .as_ref()
        .map_or(0, |volume| volume.probes.len());
    let texel_bytes = (size_of::<LightmapTexel>() + size_of::<LightmapSh1Texel>()) as u64;
    // Compute in u128 so hostile dimensions cannot wrap even before applying the limit.
    let per_layer = u128::from(width) * u128::from(height) * u128::from(texel_bytes)
        + probe_count as u128 * size_of::<Sh9Probe>() as u128;
    if group_count > MAX_GROUPS
        || (group_count as u128 + 1) * per_layer > MAX_RETAINED_BYTES as u128
    {
        return Err(RelightableBakeError::BudgetExceeded);
    }
    Ok(())
}

fn set_owners(
    owners: &mut [Option<usize>],
    indices: &[usize],
    group_id: usize,
) -> Result<(), RelightableBakeError> {
    for &index in indices {
        let owner = owners
            .get_mut(index)
            .ok_or(RelightableBakeError::InvalidEmitterIndex)?;
        if owner.replace(group_id).is_some() {
            return Err(RelightableBakeError::InvalidEmitterIndex);
        }
    }
    Ok(())
}

fn nonnegative_finite(value: &f32) -> bool {
    value.is_finite() && *value >= 0.0
}

fn add_rgb(dst: &mut [f32; 4], src: [f32; 4], multiplier: &[f32; 3]) {
    for (ch, &scale) in multiplier.iter().enumerate() {
        dst[ch] += src[ch] * scale;
    }
}

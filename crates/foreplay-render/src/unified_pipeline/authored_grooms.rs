// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::sync::Arc;

use bevy_math::{Mat4, Vec3};
use foreplay_persona::authored_groom::{AUTHORED_GROOM_DUAL_SCATTER_WEIGHT, AuthoredGroomLook};
use foreplay_persona::{HairStrand, HairVolumeVoxelGrid};

use crate::{
    PerspectiveCamera3D,
    clustered_lighting::ClusteredLight3D,
    lumen_vsm_hair_volumes::MarschnerHairParams,
    persona_hair_gpu::{HeroStrandSegmentGpu, HeroStrandUniformsGpu, PersonaHeroStrandPass},
    wgpu_backend::{HardwareLightType, RenderHardwareError},
};

/// Posed, world-space authored curves for the unified scene's Hero Strand pass.
#[derive(Clone, Debug)]
pub struct UnifiedAuthoredGroomDraw {
    segments: Arc<[HeroStrandSegmentGpu]>,
    bounds: [Vec3; 2],
    radii_m: [f32; 2],
    look: AuthoredGroomLook,
    /// Round-19 opt-in H06: 32³ self-shadow density grid built from the posed
    /// world-space strands, plus the fill amount / chroma retention.
    voxel_grid: Option<Arc<HairVolumeVoxelGrid>>,
    shadow_fill: f32,
    shadow_chroma: f32,
}

impl UnifiedAuthoredGroomDraw {
    /// Round-13 default: the shared authored-groom look
    /// (`AuthoredGroomLook::ROUND12`).
    pub fn from_world_strands(strands: &[HairStrand], scale: f32) -> Self {
        Self::from_world_strands_with_look(strands, scale, AuthoredGroomLook::default())
    }

    /// Same geometry, with an explicit shared look (e.g. `AuthoredGroomLook::LEGACY`
    /// for legacy reproductions, or a document look field later).
    pub fn from_world_strands_with_look(
        strands: &[HairStrand],
        scale: f32,
        look: AuthoredGroomLook,
    ) -> Self {
        Self::from_world_strands_with_look_and_vertex_tints(strands, None, scale, look)
    }

    /// As [`Self::from_world_strands_with_look`], with optional per-point
    /// tints (root first, then each control point) so a strand can change
    /// colour from root to tip. Mismatched entries use the strand tint.
    pub fn from_world_strands_with_look_and_vertex_tints(
        strands: &[HairStrand],
        vertex_tints: Option<&[Vec<Vec3>]>,
        scale: f32,
        look: AuthoredGroomLook,
    ) -> Self {
        let radii_m = [0.00001 * scale, 0.00025 * scale];
        let segments = PersonaHeroStrandPass::pack_strand_segments_with_vertex_tints(
            strands,
            vertex_tints,
            1,
            radii_m[0],
            radii_m[1],
        );
        let mut bounds = [Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)];
        for strand in strands {
            for position in std::iter::once(&strand.root_pos).chain(&strand.control_points) {
                bounds[0] = bounds[0].min(*position);
                bounds[1] = bounds[1].max(*position);
            }
        }
        Self {
            segments: segments.into(),
            bounds,
            radii_m,
            look,
            voxel_grid: None,
            shadow_fill: 0.0,
            shadow_chroma: 1.0,
        }
    }

    /// Round-19 opt-in H06 self-shadow for the unified (Player) pass: attach
    /// the density grid and the calibrated fill/chroma settings.
    pub fn with_self_shadow(
        mut self,
        voxel_grid: HairVolumeVoxelGrid,
        shadow_fill: f32,
        shadow_chroma: f32,
    ) -> Self {
        self.voxel_grid = Some(Arc::new(voxel_grid));
        self.shadow_fill = shadow_fill.max(0.0);
        self.shadow_chroma = shadow_chroma.clamp(0.0, 1.0);
        self
    }

    /// True when this draw carries an H06 self-shadow voxel grid.
    pub fn has_self_shadow(&self) -> bool {
        self.voxel_grid.is_some()
    }

    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    /// The authored-groom shading look this draw was built with.
    pub fn look(&self) -> AuthoredGroomLook {
        self.look
    }
}

/// Studio-compatible mapping of the shared authored-groom look into the
/// uniform block the hero-strand WGSL reads (`marschner_a` / `marschner_b`).
pub(crate) fn authored_hair_marschner_params(look: &AuthoredGroomLook) -> MarschnerHairParams {
    MarschnerHairParams {
        melanin: look.melanin.clamp(0.0, 1.0),
        pheomelanin_redness: look.pheomelanin_redness.clamp(0.0, 1.0),
        longitudinal_roughness: look.roughness_longitudinal.clamp(0.03, 1.0),
        azimuthal_roughness: look.roughness_azimuthal.clamp(0.03, 1.0),
        cuticle_tilt_rad: look.cuticle_tilt_rad.clamp(-0.35, 0.35),
        ior: look.ior.clamp(1.05, 2.5),
        backlit: look.backlit.max(0.0),
        specular_scale: look.specular_scale.max(0.0),
    }
}

#[derive(Debug)]
pub(super) struct AuthoredGroomPass {
    pass: PersonaHeroStrandPass,
    uploaded: Option<Arc<[HeroStrandSegmentGpu]>>,
    uploaded_shadow: Option<Arc<HairVolumeVoxelGrid>>,
}

impl AuthoredGroomPass {
    pub(super) fn new(device: &wgpu::Device) -> Result<Self, RenderHardwareError> {
        let pass = PersonaHeroStrandPass::new(
            device,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Depth32Float,
        )
        .map_err(RenderHardwareError::Execution)?;
        Ok(Self {
            pass,
            uploaded: None,
            uploaded_shadow: None,
        })
    }

    pub(super) fn stage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        groom: &UnifiedAuthoredGroomDraw,
        camera: &PerspectiveCamera3D,
        projection: Mat4,
        dimensions: [u32; 2],
        lights: &[ClusteredLight3D],
    ) -> Result<(), RenderHardwareError> {
        if self
            .uploaded
            .as_ref()
            .is_none_or(|uploaded| !Arc::ptr_eq(uploaded, &groom.segments))
        {
            // Grooms larger than one storage binding are split into chunks by
            // `PersonaHeroStrandPass::upload_segments`.
            self.pass.upload_segments(device, queue, &groom.segments);
            self.uploaded = Some(groom.segments.clone());
        }

        let light = lights
            .iter()
            .find(|light| light.light_type == HardwareLightType::Directional);
        let direction = light.map_or(Vec3::new(0.35, 0.78, 0.52), |light| {
            -Vec3::from_array(light.direction)
        });
        let fallback_grid;
        let grid: &HairVolumeVoxelGrid = match &groom.voxel_grid {
            Some(grid) => grid,
            None => {
                let padding = Vec3::splat(0.02);
                fallback_grid = HairVolumeVoxelGrid::new(
                    groom.bounds[0] - padding,
                    groom.bounds[1] + padding,
                    [4; 3],
                    0.25,
                    8.0,
                );
                &fallback_grid
            }
        };
        if let Some(grid) = &groom.voxel_grid
            && self
                .uploaded_shadow
                .as_ref()
                .is_none_or(|uploaded| !Arc::ptr_eq(uploaded, grid))
        {
            // Round 19: the same 3D density upload the Studio hero pass uses.
            self.pass.upload_voxel_grid(device, queue, grid, direction);
            self.uploaded_shadow = Some(grid.clone());
        }
        // Round 13: the shared authored-groom look, not MarschnerHairParams::default()
        // (which was the dark-raven preset, roughness 0.18 / 0.24).
        let appearance = authored_hair_marschner_params(&groom.look);
        let mut uniforms = HeroStrandUniformsGpu::from_params(
            &appearance,
            projection,
            camera.position,
            direction,
            grid,
            dimensions[0],
            dimensions[1],
        );
        if groom.voxel_grid.is_some() {
            uniforms.shadow_energy[0] = 1.0;
            uniforms.shadow_energy[1] = groom.shadow_fill.max(0.0);
            uniforms.shadow_energy[2] = groom.shadow_chroma.clamp(0.0, 1.0);
        }
        uniforms.strand_radius_and_flags[..2].copy_from_slice(&groom.radii_m);
        uniforms.light_color_dual_scatter[3] =
            AUTHORED_GROOM_DUAL_SCATTER_WEIGHT * groom.look.dual_scatter_scale.max(0.0);
        if let Some(light) = light {
            uniforms.light_dir_intensity[3] = light.energy;
            uniforms.light_color_dual_scatter[..3].copy_from_slice(&light.color);
        }
        self.pass.set_uniforms(queue, &uniforms);
        Ok(())
    }

    pub(super) fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        depth: &wgpu::TextureView,
    ) {
        self.pass.draw(
            encoder,
            color,
            depth,
            wgpu::LoadOp::Load,
            wgpu::LoadOp::Load,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persona_hair_gpu::{HeroStrandUniformsGpu, PERSONA_HAIR_STRAND_3D_WGSL};

    #[test]
    fn round12_shared_look_reaches_the_strand_uniform_roughness() {
        let params = authored_hair_marschner_params(&AuthoredGroomLook::ROUND12);
        assert!((params.longitudinal_roughness - 0.55).abs() < 1e-6);
        assert!((params.azimuthal_roughness - 0.75).abs() < 1e-6);
        let grid =
            HairVolumeVoxelGrid::new(Vec3::splat(-0.2), Vec3::splat(0.2), [2, 2, 2], 0.25, 8.0);
        let uniforms = HeroStrandUniformsGpu::from_params(
            &params,
            Mat4::IDENTITY,
            Vec3::new(0.0, 1.6, 0.5),
            Vec3::new(0.3, 0.8, 0.5),
            &grid,
            256,
            256,
        );
        assert!((uniforms.marschner_a[0] - 0.83).abs() < 1e-6);
        assert!((uniforms.marschner_a[1] - 0.24).abs() < 1e-6);
        assert!((uniforms.marschner_a[2] - 0.55).abs() < 1e-6);
        assert!((uniforms.marschner_a[3] - 0.75).abs() < 1e-6);
        assert!((uniforms.marschner_b[0] - 0.058).abs() < 1e-6);
        assert!((uniforms.marschner_b[2] - 1.05).abs() < 1e-6);
        assert!((uniforms.marschner_b[3] - 1.15).abs() < 1e-6);
        // The shared hero-strand WGSL actually consumes these lanes.
        assert!(PERSONA_HAIR_STRAND_3D_WGSL.contains("u_hero.marschner_a.z"));
        assert!(PERSONA_HAIR_STRAND_3D_WGSL.contains("u_hero.marschner_a.w"));
    }

    #[test]
    fn unified_draw_carries_the_shared_look() {
        let strand = HairStrand {
            root_pos: Vec3::ZERO,
            root_normal: Vec3::Y,
            control_points: vec![Vec3::new(0.0, 0.05, 0.0)],
            widths: vec![0.00005, 0.00005],
            tint: Vec3::splat(0.5),
        };
        let default = UnifiedAuthoredGroomDraw::from_world_strands(&[strand.clone()], 1.0);
        assert_eq!(default.look(), AuthoredGroomLook::ROUND15);
        let legacy = UnifiedAuthoredGroomDraw::from_world_strands_with_look(
            &[strand],
            1.0,
            AuthoredGroomLook::LEGACY,
        );
        assert_eq!(legacy.look(), AuthoredGroomLook::LEGACY);
    }

    #[test]
    fn unified_draw_self_shadow_is_opt_in_and_carries_grid() {
        let strand = HairStrand {
            root_pos: Vec3::ZERO,
            root_normal: Vec3::Y,
            control_points: vec![Vec3::new(0.0, 0.05, 0.0)],
            widths: vec![0.00005, 0.00005],
            tint: Vec3::splat(0.5),
        };
        let draw = UnifiedAuthoredGroomDraw::from_world_strands(&[strand.clone()], 1.0);
        assert!(!draw.has_self_shadow());
        let grid =
            HairVolumeVoxelGrid::new(Vec3::splat(-0.2), Vec3::splat(0.2), [4, 4, 4], 0.25, 8.0);
        let shadowed = draw.with_self_shadow(grid, 3.0, 0.5);
        assert!(shadowed.has_self_shadow());
    }

    #[test]
    fn legacy_shared_look_is_the_old_roughness() {
        let params = authored_hair_marschner_params(&AuthoredGroomLook::LEGACY);
        assert!((params.longitudinal_roughness - 0.22).abs() < 1e-6);
        assert!((params.azimuthal_roughness - 0.34).abs() < 1e-6);
        assert!((params.melanin - 0.83).abs() < 1e-6);
        assert!((params.pheomelanin_redness - 0.24).abs() < 1e-6);
    }
}

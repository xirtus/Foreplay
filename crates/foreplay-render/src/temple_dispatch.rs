// SPDX-License-Identifier: MPL-2.0
//! Compute path shared by the live Coastal Temple player and the capture tool.
//! The 16 KiB path retains one transient hit buffer across its two passes.
//! Neither path requires readback to display a frame.

use crate::temple_gpu::{
    AUDIO_SAMPLES, FULL_WGSL, GEOMETRY_WGSL, HIT_BYTES, REFERENCE_WGSL, SHADE_WGSL, TILE_SIZE,
    TempleFrame, pack_banks, pack_reference, temple_workgroups,
};
use crate::vram_lean::{TransientResourceDesc, TransientVramAliaser};
use wgpu::util::DeviceExt;

pub const TEMPLE_SEED: u32 = 0xc0a5_7a11;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TempleProfile {
    Full,
    Split,
    Reference,
}

impl TempleProfile {
    /// Select with the granted *device* limits. A 32 KiB adapter may have
    /// granted only the portable 16 KiB minimum to an existing engine device.
    pub fn supported(storage_size: u32) -> Option<Self> {
        match storage_size {
            32768.. => Some(Self::Full),
            16384.. => Some(Self::Split),
            _ => None,
        }
    }

    pub const fn pass_count(self) -> u32 {
        if matches!(self, Self::Split) { 2 } else { 1 }
    }

    pub const fn workgroup_bytes(self) -> u32 {
        match self {
            Self::Full => 32768,
            Self::Split | Self::Reference => 16384,
        }
    }
}

#[derive(Debug)]
struct Stage {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
}

#[derive(Debug)]
pub struct TempleRenderer {
    width: u32,
    height: u32,
    profile: TempleProfile,
    stages: Vec<Stage>,
    params: wgpu::Buffer,
    rgba: wgpu::Buffer,
    audio: wgpu::Buffer,
    scene: wgpu::Buffer,
    transient_bytes: u64,
}

fn sizes(
    limits: &wgpu::Limits,
    profile: TempleProfile,
    width: u32,
    height: u32,
) -> Result<(u64, u64), &'static str> {
    let pixels = u64::from(width) * u64::from(height);
    let [x, y, _] = temple_workgroups(width, height);
    if pixels < AUDIO_SAMPLES as u64
        || pixels > u64::from(u32::MAX)
        || x.max(y) > limits.max_compute_workgroups_per_dimension
    {
        return Err("invalid Temple dimensions or dispatch count");
    }
    if limits.max_compute_workgroup_storage_size < profile.workgroup_bytes() {
        return Err("insufficient workgroup storage for Temple profile");
    }
    if limits.max_compute_workgroup_size_x < TILE_SIZE
        || limits.max_compute_workgroup_size_y < TILE_SIZE
        || limits.max_compute_invocations_per_workgroup < TILE_SIZE * TILE_SIZE
    {
        return Err("Temple requires a 16x16 compute workgroup");
    }
    let rgba = pixels * 4;
    let hits = if profile == TempleProfile::Split {
        pixels * HIT_BYTES as u64
    } else {
        0
    };
    if rgba.max(hits)
        > limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
    {
        return Err("Temple output or transient exceeds GPU buffer limits");
    }
    Ok((rgba, hits))
}

impl TempleRenderer {
    /// Allocate static bindings once. A validation scope on the caller can
    /// capture backend-specific compilation errors during construction.
    pub fn new(
        device: &wgpu::Device,
        profile: TempleProfile,
        width: u32,
        height: u32,
        seed: u32,
    ) -> Result<Self, &'static str> {
        let limits = device.limits();
        let (color_bytes, hit_bytes) = sizes(&limits, profile, width, height)?;
        let storage = wgpu::BufferUsages::STORAGE;
        let export = storage | wgpu::BufferUsages::COPY_SRC;
        let upload = |data: &[u32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Temple scene"),
                contents: bytemuck::cast_slice(data),
                usage: storage | wgpu::BufferUsages::COPY_DST,
            })
        };
        let scene = match profile {
            TempleProfile::Reference => upload(&pack_reference(seed)),
            _ => upload(&pack_banks(seed)),
        };
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let params = buffer(
            "Temple frame",
            size_of::<TempleFrame>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let rgba = buffer("Temple RGBA8", color_bytes, export);
        let audio = buffer(
            "Temple mono",
            (AUDIO_SAMPLES * size_of::<f32>()) as u64,
            export,
        );
        let hits = (hit_bytes > 0).then(|| {
            let plan = TransientVramAliaser::solve_aliasing(&[TransientResourceDesc {
                id: 0,
                name: "Temple hits".into(),
                byte_size: hit_bytes,
                alignment: u64::from(limits.min_storage_buffer_offset_alignment),
                first_pass: 0,
                last_pass: 1,
            }]);
            debug_assert!(plan.verify_no_lifetime_overlaps());
            debug_assert_eq!(plan.placements[0].heap_offset, 0);
            buffer("Temple transient", plan.aliased_heap_bytes, storage)
        });
        let stage = |label, source: &'static str, bindings: &[(u32, &wgpu::Buffer)]| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &shader,
                entry_point: Some("temple"),
                // All 64 lanes fill each bank before its first read and
                // synchronize in stage_geometry / stage_shade. Naga's extra
                // zero-fill loop generates an undeclared gl_WorkGroupSize
                // on MoltenVK 1.4.2 and duplicates the entire upload.
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            });
            let entries: Vec<_> = bindings
                .iter()
                .map(|&(binding, buf)| wgpu::BindGroupEntry {
                    binding,
                    resource: buf.as_entire_binding(),
                })
                .collect();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            Stage { pipeline, group }
        };
        let stages = if let Some(hit) = &hits {
            vec![
                stage(
                    "Temple geometry",
                    GEOMETRY_WGSL,
                    &[(0, &scene), (1, &params), (3, hit)],
                ),
                stage(
                    "Temple shade",
                    SHADE_WGSL,
                    &[(0, &scene), (1, &params), (2, &rgba), (3, hit), (4, &audio)],
                ),
            ]
        } else {
            let source = if profile == TempleProfile::Full {
                FULL_WGSL
            } else {
                REFERENCE_WGSL
            };
            vec![stage(
                "Temple",
                source,
                &[(0, &scene), (1, &params), (2, &rgba), (4, &audio)],
            )]
        };
        Ok(Self {
            width,
            height,
            profile,
            stages,
            params,
            rgba,
            audio,
            scene,
            transient_bytes: hits.as_ref().map_or(0, wgpu::Buffer::size),
        })
    }

    pub fn rgba(&self) -> &wgpu::Buffer {
        &self.rgba
    }
    pub fn audio(&self) -> &wgpu::Buffer {
        &self.audio
    }
    pub fn profile(&self) -> TempleProfile {
        self.profile
    }
    pub fn scene_bytes(&self) -> u64 {
        self.scene.size()
    }
    pub fn transient_bytes(&self) -> u64 {
        self.transient_bytes
    }

    /// Stream a new packed scene without rebuilding pipelines or bind groups.
    /// The next queue submission sees the entire replacement.
    pub fn upload_banks(
        &self,
        queue: &wgpu::Queue,
        words: &[u32; 8192],
    ) -> Result<(), &'static str> {
        if self.profile == TempleProfile::Reference {
            return Err("packed banks are incompatible with full precision inputs");
        }
        queue.write_buffer(&self.scene, 0, bytemuck::cast_slice(words));
        Ok(())
    }

    /// Replace the expanded scene for the reference pipeline only.
    pub fn upload_reference(&self, queue: &wgpu::Queue, words: &[u32]) -> Result<(), &'static str> {
        if self.profile != TempleProfile::Reference
            || std::mem::size_of_val(words) as u64 != self.scene_bytes()
        {
            return Err("expected a complete full precision scene on the reference profile");
        }
        queue.write_buffer(&self.scene, 0, bytemuck::cast_slice(words));
        Ok(())
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Encode one frame. Submit the encoder before updating this renderer
    /// again. Optional GPU timestamps use two slots per compute pass.
    pub fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &TempleFrame,
        timestamps: Option<&wgpu::QuerySet>,
    ) -> Result<(), &'static str> {
        if self.dimensions() != (frame.width, frame.height)
            || ![frame.time, frame.yaw, frame.hero_x, frame.hero_z]
                .iter()
                .all(|v| v.is_finite())
            || !(0.0..=1.0).contains(&frame.drive)
            || !(0.0..=1.0).contains(&frame.impact)
        {
            return Err("invalid Temple frame uniforms");
        }
        if let Some(set) = timestamps
            && (!matches!(set.ty(), wgpu::QueryType::Timestamp)
                || set.count() < self.profile.pass_count() * 2)
        {
            return Err("insufficient Temple timestamp query slots");
        }
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(frame));
        for (i, stage) in self.stages.iter().enumerate() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Temple"),
                timestamp_writes: timestamps.map(|query_set| wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(2 * i as u32),
                    end_of_pass_write_index: Some(2 * i as u32 + 1),
                }),
            });
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &stage.group, &[]);
            let [x, y, z] = temple_workgroups(self.width, self.height);
            pass.dispatch_workgroups(x, y, z);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_devices_without_a_complete_tile() {
        let profile = TempleProfile::Split;
        for limits in [
            wgpu::Limits {
                max_compute_workgroup_size_x: 15,
                ..Default::default()
            },
            wgpu::Limits {
                max_compute_workgroup_size_y: 15,
                ..Default::default()
            },
            wgpu::Limits {
                max_compute_invocations_per_workgroup: 255,
                ..Default::default()
            },
        ] {
            assert!(sizes(&limits, profile, 16, 16).is_err());
        }
    }

    #[test]
    fn dispatch_limits_count_tiles_instead_of_lane_blocks() {
        let limits = wgpu::Limits {
            max_compute_workgroups_per_dimension: 1,
            ..Default::default()
        };
        assert!(sizes(&limits, TempleProfile::Split, 16, 16).is_ok());
        assert!(sizes(&limits, TempleProfile::Split, 17, 16).is_err());
        assert!(sizes(&limits, TempleProfile::Split, 16, 17).is_err());
    }

    #[test]
    fn grant_controls_profile_and_scratch() {
        assert_eq!(TempleProfile::supported(16383), None);
        assert_eq!(TempleProfile::supported(32767), Some(TempleProfile::Split));
        assert_eq!(TempleProfile::supported(32768), Some(TempleProfile::Full));
        let limits = wgpu::Limits::default();
        let split = TempleProfile::Split;
        assert_eq!(
            sizes(&limits, split, 17, 17).unwrap(),
            (17 * 17 * 4, 17 * 17 * 48)
        );
        assert!(sizes(&limits, split, 15, 17).is_err());
        assert!(sizes(&limits, split, 4096, 4096).is_err());
        assert!(sizes(&limits, split, u32::MAX, u32::MAX).is_err());
        assert!(sizes(&limits, TempleProfile::Full, 16, 16).is_err());
    }
}
